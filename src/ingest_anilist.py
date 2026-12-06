"""AniList GraphQL ingester for anime and manga."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ANILIST_ENDPOINT = "https://graphql.anilist.co"

ANILIST_QUERY = """
query ($page: Int, $perPage: Int, $type: MediaType, $popularityLesser: Int) {
  Page(page: $page, perPage: $perPage) {
    pageInfo {
      currentPage
      hasNextPage
      lastPage
    }
    media(type: $type, sort: POPULARITY_DESC, popularity_lesser: $popularityLesser) {
      id
      title {
        romaji
        english
        native
      }
      synonyms
      format
      status
      description(asHtml: false)
      season
      seasonYear
      startDate {
        year
        month
        day
      }
      episodes
      chapters
      volumes
      genres
      tags {
        name
        rank
        isMediaSpoiler
        isGeneralSpoiler
      }
      averageScore
      popularity
      favourites
      coverImage {
        extraLarge
        large
      }
      isAdult
      siteUrl
      studios(isMain: true) {
        nodes {
          name
        }
      }
      staff(perPage: 10) {
        edges {
          role
          node {
            name {
              full
            }
          }
        }
      }
      relations {
        edges {
          relationType
          node {
            id
            type
          }
        }
      }
    }
  }
}
"""


def _post_with_backoff(
    session: requests.Session,
    query: str,
    variables: dict[str, Any],
    max_retries: int = 6,
) -> dict[str, Any]:
    """POST a GraphQL query to AniList, backing off on HTTP 429 or transient errors."""
    for attempt in range(max_retries):
        resp = session.post(
            ANILIST_ENDPOINT,
            json={"query": query, "variables": variables},
            timeout=30,
        )
        if resp.status_code == 429:
            retry_after = float(resp.headers.get("Retry-After", 2 ** (attempt + 1)))
            time.sleep(max(retry_after, 1.0))
            continue
        if resp.status_code >= 500:
            time.sleep(2 ** (attempt + 1))
            continue
        resp.raise_for_status()
        remaining = resp.headers.get("X-RateLimit-Remaining")
        if remaining is not None and int(remaining) <= 2:
            time.sleep(2.0)
        return resp.json()
    raise RuntimeError(f"AniList API failed after {max_retries} retries for {variables}")


def _flatten_media(item: dict[str, Any], medium: str) -> dict[str, Any]:
    """Flatten a single AniList Media object into a parquet-friendly dict."""
    title_obj = item.get("title") or {}
    start_date = item.get("startDate") or {}
    cover = item.get("coverImage") or {}
    tags = [
        {"name": t["name"], "weight": int(t.get("rank") or 0)}
        for t in (item.get("tags") or [])
        if not t.get("isMediaSpoiler") and not t.get("isGeneralSpoiler")
    ]
    studios = [n["name"] for n in ((item.get("studios") or {}).get("nodes") or []) if n.get("name")]
    authors = [
        e["node"]["name"]["full"]
        for e in ((item.get("staff") or {}).get("edges") or [])
        if (e.get("node") or {}).get("name", {}).get("full")
        and any(k in (e.get("role") or "").lower() for k in ("story", "art", "original creator"))
    ]
    relations = [
        {
            "id": f"{(e['node'].get('type') or '').lower()}:al{e['node']['id']}",
            "type": (e.get("relationType") or "").lower(),
        }
        for e in ((item.get("relations") or {}).get("edges") or [])
        if (e.get("node") or {}).get("id")
    ]
    return {
        "anilist_id": int(item["id"]),
        "medium": medium,
        "title_romaji": title_obj.get("romaji"),
        "title_english": title_obj.get("english"),
        "title_native": title_obj.get("native"),
        "synonyms": item.get("synonyms") or [],
        "format": item.get("format"),
        "status": item.get("status"),
        "description": item.get("description"),
        "season": item.get("season"),
        "season_year": item.get("seasonYear"),
        "start_year": start_date.get("year"),
        "episodes": item.get("episodes"),
        "chapters": item.get("chapters"),
        "volumes": item.get("volumes"),
        "genres": item.get("genres") or [],
        "tags": tags,
        "average_score": item.get("averageScore"),
        "popularity": item.get("popularity"),
        "favourites": item.get("favourites"),
        "image_url": cover.get("extraLarge") or cover.get("large"),
        "is_adult": bool(item.get("isAdult", False)),
        "site_url": item.get("siteUrl"),
        "studios": studios,
        "authors": authors,
        "relations": relations,
    }


def run_ingest_anilist(
    medium: str,
    raw_dir: Path,
    max_records: int = 20_000,
    per_page: int = 50,
    force_refresh: bool = False,
    session: requests.Session | None = None,
) -> Path:
    """Fetch anime or manga from AniList GraphQL API, cache pages, and write parquet."""
    media_type = medium.upper()
    if media_type not in ("ANIME", "MANGA"):
        raise ValueError(f"Unsupported AniList medium: {medium}")

    cache_dir = raw_dir / "cache" / f"anilist_{medium}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / f"anilist_{medium}.parquet"

    own_session = session is None
    sess = session or requests.Session()
    records: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    page = 1
    batch = 0
    popularity_lesser: int | None = None

    try:
        while len(records) < max_records:
            cache_name = f"page_{page:04d}.json" if batch == 0 else f"b{batch}_page_{page:04d}.json"
            cache_file = cache_dir / cache_name
            if cache_file.exists() and not force_refresh:
                payload = json.loads(cache_file.read_text(encoding="utf-8"))
            else:
                variables: dict[str, Any] = {"page": page, "perPage": per_page, "type": media_type}
                if popularity_lesser is not None:
                    variables["popularityLesser"] = popularity_lesser
                payload = _post_with_backoff(sess, ANILIST_QUERY, variables)
                cache_file.write_text(json.dumps(payload), encoding="utf-8")
                time.sleep(0.7)

            page_data = (payload.get("data") or {}).get("Page") or {}
            media_list = page_data.get("media") or []
            if not media_list:
                break

            min_pop = None
            for item in media_list:
                aid = int(item["id"])
                pop = item.get("popularity")
                if pop is not None:
                    min_pop = pop if min_pop is None else min(min_pop, int(pop))
                if aid not in seen_ids:
                    seen_ids.add(aid)
                    records.append(_flatten_media(item, medium))

            has_next = bool((page_data.get("pageInfo") or {}).get("hasNextPage", False))
            if not has_next:
                break
            if page >= 100:
                if min_pop is None or min_pop <= 0:
                    break
                popularity_lesser = min_pop + 1
                batch += 1
                page = 1
            else:
                page += 1
    finally:
        if own_session:
            sess.close()

    df = pd.DataFrame(records[:max_records])
    df.to_parquet(out_path, index=False)
    return out_path
