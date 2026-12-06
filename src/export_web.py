"""Module 7: Web export.

Exports:
- `web/data/points.json`
- `web/data/neighbors.json` (top-12 neighbors in ORIGINAL blended embedding space)
- `web/data/clusters.json`
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.config import DATA_INTERIM, DATA_PROCESSED, ROOT_DIR

WEB_DATA_DIR = ROOT_DIR / "web" / "data"


def run_export_web(
    interim_dir: Path = DATA_INTERIM,
    processed_dir: Path = DATA_PROCESSED,
    web_data_dir: Path = WEB_DATA_DIR,
    top_k_neighbors: int = 12,
    interim_parquet: Path | None = None,
    medium: str = "vn",
) -> tuple[Path, Path, Path]:
    """Export points.json, neighbors.json, and clusters.json for the static web app."""
    web_data_dir.mkdir(parents=True, exist_ok=True)

    pq_path = interim_parquet or (interim_dir / "vns.parquet")
    vns = pd.read_parquet(pq_path)
    coords = pd.read_parquet(processed_dir / "coords.parquet")
    df = vns.merge(coords, on="id", how="inner")

    emb_path = processed_dir / "embeddings_blend.npy"
    if not emb_path.exists():
        emb_path = processed_dir / "embeddings_blended.npy"
    emb = np.load(emb_path)

    # Top-12 neighbors in original embedding space
    nn = NearestNeighbors(n_neighbors=top_k_neighbors + 1, metric="cosine").fit(emb)
    _, indices = nn.kneighbors(emb)
    ids = df["id"].astype(str).tolist()
    neighbors_map = {
        ids[i]: [ids[j] for j in indices[i][1:]]
        for i in range(len(ids))
    }

    points = []
    for r in df.itertuples(index=False):
        top_tags = [
            str(t["name"])
            for t in (list(r.tags)[:5] if r.tags is not None else [])
            if isinstance(t, dict) and t.get("name")
        ]
        desc = (getattr(r, "description", None) or "")[:280]
        raw_year = getattr(r, "year", getattr(r, "released", None))
        raw_adult = getattr(r, "adult_flag", getattr(r, "has_adult_tags", False))
        pt: dict = {
            "id": str(r.id),
            "medium": medium,
            "title": str(r.title),
            "year": int(raw_year) if pd.notna(raw_year) else None,
            "tags": top_tags,
            "x": round(float(r.x), 5),
            "y": round(float(r.y), 5),
            "cluster": int(r.cluster_id),
            "rating": round(float(r.rating), 2) if pd.notna(r.rating) else None,
            "votecount": int(r.votecount),
            "image_url": str(r.image_url) if pd.notna(r.image_url) else None,
            "adult_flag": bool(raw_adult),
            "description": desc,
        }
        if hasattr(r, "genres") and r.genres is not None:
            pt["genres"] = [str(g) for g in list(r.genres)[:5]]
        if hasattr(r, "source_url") and pd.notna(r.source_url):
            pt["source_url"] = str(r.source_url)

        if medium == "vn":
            pt["olang"] = str(r.olang) if pd.notna(getattr(r, "olang", None)) else None
            pt["length"] = int(r.length) if pd.notna(getattr(r, "length", None)) else None
            pt["developers"] = list(r.developers)[:3] if getattr(r, "developers", None) is not None else []
            pt["image_sexual"] = round(float(r.image_sexual), 2) if pd.notna(getattr(r, "image_sexual", None)) else 0.0
            pt["image_violence"] = round(float(r.image_violence), 2) if pd.notna(getattr(r, "image_violence", None)) else 0.0
        elif medium == "anime":
            pt["episodes"] = int(r.episodes) if pd.notna(getattr(r, "episodes", None)) else None
            pt["studios"] = list(r.studios)[:3] if getattr(r, "studios", None) is not None else []
            pt["season"] = str(r.season) if pd.notna(getattr(r, "season", None)) else None
            pt["format"] = str(r.format) if pd.notna(getattr(r, "format", None)) else None
        elif medium == "manga":
            pt["chapters"] = int(r.chapters) if pd.notna(getattr(r, "chapters", None)) else None
            pt["volumes"] = int(r.volumes) if pd.notna(getattr(r, "volumes", None)) else None
            pt["authors"] = list(r.authors)[:3] if getattr(r, "authors", None) is not None else []
            pt["status"] = str(r.status) if pd.notna(getattr(r, "status", None)) else None

        points.append(pt)

    points_path = web_data_dir / "points.json"
    neighbors_path = web_data_dir / "neighbors.json"
    clusters_path = web_data_dir / "clusters.json"

    points_path.write_text(json.dumps(points, separators=(",", ":")), encoding="utf-8")
    neighbors_path.write_text(json.dumps(neighbors_map, separators=(",", ":")), encoding="utf-8")
    clusters_src = processed_dir / "clusters.json"
    if clusters_src.exists():
        clusters_path.write_text(clusters_src.read_text(encoding="utf-8"), encoding="utf-8")

    return points_path, neighbors_path, clusters_path


def write_manifest(web_root_data: Path = WEB_DATA_DIR) -> Path:
    """Write web/data/manifest.json listing available media tabs."""
    candidates = [
        ("anime", "Anime", web_root_data / "anime" / "points.json", "data/anime"),
        ("manga", "Manga", web_root_data / "manga" / "points.json", "data/manga"),
        ("vn", "Visual Novels", web_root_data / "points.json", "data"),
    ]
    media_list = [
        {"id": mid, "label": label, "path": rel_path}
        for mid, label, pts_path, rel_path in candidates
        if pts_path.exists()
    ]
    manifest = {
        "default": "anime" if any(m["id"] == "anime" for m in media_list) else (media_list[0]["id"] if media_list else "vn"),
        "media": media_list,
    }
    manifest_path = web_root_data / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


if __name__ == "__main__":
    from src.config import load_config, parse_medium_arg

    cfg = load_config(parse_medium_arg())
    p_path, n_path, c_path = run_export_web(
        interim_dir=cfg.interim_parquet.parent,
        processed_dir=cfg.data_processed,
        web_data_dir=cfg.web_data_dir,
        interim_parquet=cfg.interim_parquet,
        medium=cfg.medium,
    )
    m_path = write_manifest(WEB_DATA_DIR)
    total_gz = sum(len(gzip.compress(p.read_bytes())) for p in (p_path, n_path, c_path))
    print(f"Exported {p_path.name}, {n_path.name}, {c_path.name} (total gzipped: {total_gz / 1024 / 1024:.2f} MB); manifest: {m_path}")
