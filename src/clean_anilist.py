"""Clean and normalize AniList anime/manga raw parquet into the shared contract."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def strip_html(text: str | None) -> str:
    """Strip HTML tags and unescape HTML entities."""
    if not isinstance(text, str) or not text.strip():
        return ""
    cleaned = _TAG_RE.sub(" ", text)
    cleaned = html.unescape(cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def _pick_title(row: pd.Series) -> tuple[str, list[str]]:
    """Pick primary title (English -> Romaji -> Native) and collect unique alt titles."""
    candidates = [row.get("title_english"), row.get("title_romaji"), row.get("title_native")]
    raw_syn = row.get("synonyms")
    synonyms = list(raw_syn) if raw_syn is not None else []
    non_empty = [str(t).strip() for t in candidates if isinstance(t, str) and t.strip()]
    primary = non_empty[0] if non_empty else f"AniList #{row['anilist_id']}"
    seen = {primary}
    alts: list[str] = []
    for t in non_empty[1:] + [str(s).strip() for s in synonyms if isinstance(s, str) and s.strip()]:
        if t not in seen:
            seen.add(t)
            alts.append(t)
    return primary, alts


def run_clean_anilist(
    medium: str,
    raw_parquet: Path,
    interim_parquet: Path,
    quality_report_path: Path,
    min_votes_if_no_desc: int = 20,
    target_top_n: int = 15_000,
    max_tags: int = 40,
) -> tuple[Path, Path]:
    """Convert raw AniList parquet to the shared interim contract and write quality report."""
    df = pd.read_parquet(raw_parquet)
    raw_count = len(df)

    # Dedupe by anilist_id
    df = df.drop_duplicates(subset=["anilist_id"]).copy()

    # Clean description
    df["description"] = df["description"].apply(strip_html)
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0).astype(int)

    # Drop entries with no description AND low popularity
    has_desc = df["description"].str.len() > 0
    df = df[has_desc | (df["popularity"] >= min_votes_if_no_desc)].copy()

    # Cap at top N by popularity
    df = df.sort_values("popularity", ascending=False).head(target_top_n).reset_index(drop=True)

    titles_alts = df.apply(_pick_title, axis=1)
    df["title"] = [t[0] for t in titles_alts]
    df["alt_titles"] = [t[1] for t in titles_alts]
    df["id"] = [f"{medium}:al{aid}" for aid in df["anilist_id"]]
    df["medium"] = medium
    df["year"] = df["season_year"].fillna(df["start_year"]).astype("Int64")
    df["rating"] = pd.to_numeric(df["average_score"], errors="coerce") / 10.0
    df["votecount"] = df["popularity"]
    df["adult_flag"] = df["is_adult"].astype(bool)
    df["source_url"] = df["site_url"].fillna("")
    df["tags"] = df["tags"].apply(
        lambda ts: sorted(list(ts) if ts is not None else [], key=lambda x: x.get("weight", 0), reverse=True)[:max_tags]
    )

    common_cols = [
        "id",
        "medium",
        "title",
        "alt_titles",
        "year",
        "description",
        "genres",
        "tags",
        "rating",
        "votecount",
        "image_url",
        "adult_flag",
        "relations",
        "source_url",
    ]
    if medium == "anime":
        extra_cols = ["episodes", "studios", "season", "format"]
    elif medium == "manga":
        extra_cols = ["chapters", "volumes", "authors", "status"]
    else:
        extra_cols = []

    out_df = df[common_cols + extra_cols].copy()
    interim_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(interim_parquet, index=False)

    year_counts = (
        out_df["year"].dropna().astype(int).value_counts().sort_index().tail(15).to_dict()
    )
    format_counts = (
        out_df["format"].fillna("UNKNOWN").value_counts().to_dict()
        if "format" in out_df.columns
        else out_df["status"].fillna("UNKNOWN").value_counts().to_dict()
    )
    report: dict[str, Any] = {
        "medium": medium,
        "raw_rows": int(raw_count),
        "cleaned_rows": int(len(out_df)),
        "missing_rates": {
            "description": round(float((out_df["description"].str.len() == 0).mean()), 4),
            "year": round(float(out_df["year"].isna().mean()), 4),
            "rating": round(float(out_df["rating"].isna().mean()), 4),
            "image_url": round(float(out_df["image_url"].isna().mean()), 4),
        },
        "adult_count": int(out_df["adult_flag"].sum()),
        "counts_by_format": {str(k): int(v) for k, v in format_counts.items()},
        "recent_year_counts": {str(k): int(v) for k, v in year_counts.items()},
    }
    quality_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return interim_parquet, quality_report_path
