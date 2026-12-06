"""Module 2: Cleaning + unification into data/interim/vns.parquet.

Merges raw VNDB tables into a single normalized table matching the shared
contract, strips BBCode/markup, drops spoiler tags, filters to the top
10-15k VNs by votecount, flags adult content, and writes a data quality report.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    DATA_INTERIM,
    DATA_RAW,
    MAX_TAGS_PER_VN,
    MIN_VOTES_IF_NO_DESC,
    TARGET_TOP_VNS,
)

_BBCODE_URL_RE = re.compile(r"\[url=[^\]]*\](.*?)\[/url\]", re.IGNORECASE | re.DOTALL)
_BBCODE_SPOILER_RE = re.compile(r"\[spoiler\].*?\[/spoiler\]", re.IGNORECASE | re.DOTALL)
_BBCODE_TAG_RE = re.compile(r"\[/?[a-zA-Z0-9_*=]+[^\]]*\]")
_WHITESPACE_RE = re.compile(r"\s+")


def strip_bbcode(text: str | None) -> str:
    """Remove VNDB BBCode tags and spoiler blocks from description text."""
    if not text or not isinstance(text, str):
        return ""
    cleaned = _BBCODE_SPOILER_RE.sub(" ", text)
    cleaned = _BBCODE_URL_RE.sub(r"\1", cleaned)
    cleaned = _BBCODE_TAG_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _image_id_to_url(image_id: str | None) -> str | None:
    """Convert VNDB image ID (e.g. 'cv20339') to its CDN URL."""
    if not image_id or not isinstance(image_id, str):
        return None
    m = re.match(r"^([a-z]+)(\d+)$", image_id.strip())
    if not m:
        return None
    prefix, num_str = m.group(1), m.group(2)
    num = int(num_str)
    return f"https://t.vndb.org/{prefix}/{num % 100:02d}/{num}.jpg"


def _parse_year(val: str | None) -> int | None:
    if not val or not isinstance(val, str):
        return None
    s = val.strip()
    if len(s) >= 4 and s[:4].isdigit():
        y = int(s[:4])
        if 1970 <= y <= 2035:
            return y
    return None


def run_clean(
    raw_dir: Path = DATA_RAW,
    interim_dir: Path = DATA_INTERIM,
    min_votes_if_no_desc: int = MIN_VOTES_IF_NO_DESC,
    target_top_vns: int = TARGET_TOP_VNS,
) -> tuple[Path, Path]:
    """Build `data/interim/vns.parquet` and `data/interim/quality_report.json`."""
    interim_dir.mkdir(parents=True, exist_ok=True)

    vn = pd.read_parquet(raw_dir / "vn.parquet")
    vn_titles = pd.read_parquet(raw_dir / "vn_titles.parquet")
    tags_df = pd.read_parquet(raw_dir / "tags.parquet")
    tags_vn = pd.read_parquet(raw_dir / "tags_vn.parquet")
    vn_relations = pd.read_parquet(raw_dir / "vn_relations.parquet")
    releases = pd.read_parquet(raw_dir / "releases.parquet")
    releases_vn = pd.read_parquet(raw_dir / "releases_vn.parquet")
    releases_titles = pd.read_parquet(raw_dir / "releases_titles.parquet")
    releases_producers = pd.read_parquet(raw_dir / "releases_producers.parquet")
    producers = pd.read_parquet(raw_dir / "producers.parquet")
    images = pd.read_parquet(raw_dir / "images.parquet")

    # Numeric conversions on vn
    vn["votecount"] = pd.to_numeric(vn["c_votecount"], errors="coerce").fillna(0).astype("int64")
    vn["rating"] = pd.to_numeric(vn["c_rating"], errors="coerce") / 100.0
    vn["length"] = pd.to_numeric(vn["length"], errors="coerce").astype("Int64")
    vn["description"] = vn["description"].map(strip_bbcode)

    # Drop VNs with no description AND fewer than N votes
    has_desc = vn["description"].str.len() > 0
    vn = vn[has_desc | (vn["votecount"] >= min_votes_if_no_desc)].copy()

    # Keep top target_top_vns by votecount
    vn = vn.sort_values("votecount", ascending=False).head(target_top_vns).reset_index(drop=True)
    keep_ids = set(vn["id"])

    # Titles: prefer English ('en') official title, else olang title, else first available
    vt = vn_titles[vn_titles["id"].isin(keep_ids)].copy()
    vt["is_en"] = (vt["lang"] == "en").astype(int)
    vt["is_off"] = (vt["official"] == "t").astype(int)
    vt = vt.sort_values(["id", "is_en", "is_off"], ascending=[True, False, False])

    primary_titles = vt.drop_duplicates("id").set_index("id")["title"].to_dict()
    alt_titles_map = (
        vt.groupby("id")["title"]
        .apply(lambda s: list(dict.fromkeys(x for x in s if isinstance(x, str) and x)))
        .to_dict()
    )

    vn["title"] = vn["id"].map(primary_titles).fillna(vn["id"])
    vn["alt_titles"] = vn["id"].map(lambda vid: [t for t in alt_titles_map.get(vid, []) if t != primary_titles.get(vid)])

    # Languages & earliest release year from releases
    rv = releases_vn[releases_vn["vid"].isin(keep_ids)][["id", "vid"]].drop_duplicates()
    rel_sub = releases[["id", "released"]].merge(rv, on="id", how="inner")
    rel_sub["year"] = rel_sub["released"].map(_parse_year)
    released_map = rel_sub.dropna(subset=["year"]).groupby("vid")["year"].min().astype(int).to_dict()
    vn["released"] = vn["id"].map(released_map).astype("Int64")

    rt = releases_titles.merge(rv, on="id", how="inner")
    langs_map = (
        rt.dropna(subset=["lang"])
        .groupby("vid")["lang"]
        .apply(lambda s: sorted(set(s.astype(str))))
        .to_dict()
    )
    vn["languages"] = vn["id"].map(lambda vid: langs_map.get(vid, []))

    # Developers from releases_producers (developer == 't')
    rp = releases_producers[releases_producers["developer"] == "t"].merge(rv, on="id", how="inner")
    rp = rp.merge(producers[["id", "name"]].rename(columns={"id": "pid"}), on="pid", how="left")
    devs_map = (
        rp.dropna(subset=["name"])
        .groupby("vid")["name"]
        .apply(lambda s: list(dict.fromkeys(s.astype(str))))
        .to_dict()
    )
    vn["developers"] = vn["id"].map(lambda vid: devs_map.get(vid, []))

    # Tags: drop spoiler tags (spoiler in {'1', '2'}) and ignored/lie votes
    tv = tags_vn[tags_vn["vid"].isin(keep_ids)].copy()
    tv = tv[(tv["ignore"] != "t") & (tv["lie"] != "t") & (~tv["spoiler"].isin(["1", "2"]))]
    tv["vote_num"] = pd.to_numeric(tv["vote"], errors="coerce").fillna(0.0)
    tv = tv[tv["vote_num"] > 0]

    tag_agg = (
        tv.groupby(["vid", "tag"], as_index=False)["vote_num"]
        .mean()
        .rename(columns={"tag": "tag_id", "vote_num": "weight"})
    )
    tag_agg = tag_agg.merge(
        tags_df[["id", "name", "cat"]].rename(columns={"id": "tag_id", "cat": "category"}),
        on="tag_id",
        how="left",
    )
    tag_agg = tag_agg.sort_values(["vid", "weight"], ascending=[True, False])

    tags_map: dict[str, list[dict]] = {}
    adult_vids: set[str] = set()
    for vid, grp in tag_agg.groupby("vid"):
        if (grp["category"] == "ero").any():
            adult_vids.add(vid)
        top_grp = grp.head(MAX_TAGS_PER_VN)
        tags_map[vid] = [
            {
                "tag_id": str(r.tag_id),
                "name": str(r.name) if pd.notna(r.name) else "",
                "category": str(r.category) if pd.notna(r.category) else "",
                "weight": round(float(r.weight), 4),
            }
            for r in top_grp.itertuples(index=False)
        ]

    vn["tags"] = vn["id"].map(lambda vid: tags_map.get(vid, []))
    vn["has_adult_tags"] = vn["id"].isin(adult_vids)

    # Images: sexual/violence averages
    img_sub = images[["id", "c_sexual_avg", "c_violence_avg"]].rename(columns={"id": "image"})
    img_sub["image_sexual"] = pd.to_numeric(img_sub["c_sexual_avg"], errors="coerce")
    img_sub["image_violence"] = pd.to_numeric(img_sub["c_violence_avg"], errors="coerce")
    vn = vn.merge(img_sub[["image", "image_sexual", "image_violence"]], on="image", how="left")
    vn["image_url"] = vn["image"].map(_image_id_to_url)

    # Relations
    rel_vn = vn_relations[vn_relations["id"].isin(keep_ids)]
    rels_map: dict[str, list[dict]] = {}
    for vid, grp in rel_vn.groupby("id"):
        rels_map[vid] = [
            {"id": str(r.vid), "type": str(r.relation)}
            for r in grp.itertuples(index=False)
        ]
    vn["relations"] = vn["id"].map(lambda vid: rels_map.get(vid, []))
    vn["source_url"] = "https://vndb.org/" + vn["id"].astype(str)

    # Select & order columns per shared contract
    contract_cols = [
        "id",
        "title",
        "alt_titles",
        "olang",
        "languages",
        "released",
        "length",
        "description",
        "tags",
        "developers",
        "rating",
        "votecount",
        "image_url",
        "image_sexual",
        "image_violence",
        "has_adult_tags",
        "relations",
        "source_url",
    ]
    out_df = vn[contract_cols].copy()
    out_path = interim_dir / "vns.parquet"
    out_df.to_parquet(out_path, index=False)

    # Data quality report
    report = {
        "row_count": int(len(out_df)),
        "missing_rates": {
            col: round(float(out_df[col].isna().mean()), 4)
            for col in ["olang", "released", "length", "rating", "image_url", "image_sexual", "image_violence"]
        },
        "empty_description_rate": round(float((out_df["description"].str.len() == 0).mean()), 4),
        "has_adult_tags_rate": round(float(out_df["has_adult_tags"].mean()), 4),
        "counts_by_length": {
            str(k): int(v) for k, v in out_df["length"].value_counts(dropna=False).items()
        },
        "top_olang": {
            str(k): int(v) for k, v in out_df["olang"].value_counts(dropna=False).head(10).items()
        },
        "released_year_min": int(out_df["released"].min()) if out_df["released"].notna().any() else None,
        "released_year_max": int(out_df["released"].max()) if out_df["released"].notna().any() else None,
    }
    report_path = interim_dir / "quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out_path, report_path


if __name__ == "__main__":
    from src.config import load_config, parse_medium_arg

    cfg = load_config(parse_medium_arg())
    if cfg.medium == "vn":
        out_p, rep_p = run_clean(raw_dir=cfg.data_raw, interim_dir=cfg.interim_parquet.parent)
    else:
        from src.clean_anilist import run_clean_anilist

        raw_pq = cfg.data_raw / f"anilist_{cfg.medium}.parquet"
        out_p, rep_p = run_clean_anilist(
            medium=cfg.medium,
            raw_parquet=raw_pq,
            interim_parquet=cfg.interim_parquet,
            quality_report_path=cfg.quality_report,
            min_votes_if_no_desc=cfg.min_votes_if_no_desc,
            target_top_n=cfg.target_top_n,
            max_tags=cfg.max_tags,
        )
    print(f"Wrote {out_p} and {rep_p}")
    print(rep_p.read_text(encoding="utf-8"))
