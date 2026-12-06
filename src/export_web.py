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
) -> tuple[Path, Path, Path]:
    """Export points.json, neighbors.json, and clusters.json for the static web app."""
    web_data_dir.mkdir(parents=True, exist_ok=True)

    vns = pd.read_parquet(interim_dir / "vns.parquet")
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
        desc = (r.description or "")[:280]
        points.append(
            {
                "id": str(r.id),
                "title": str(r.title),
                "year": int(r.released) if pd.notna(r.released) else None,
                "olang": str(r.olang) if pd.notna(r.olang) else None,
                "length": int(r.length) if pd.notna(r.length) else None,
                "developers": list(r.developers)[:3] if r.developers is not None else [],
                "tags": top_tags,
                "x": round(float(r.x), 5),
                "y": round(float(r.y), 5),
                "cluster": int(r.cluster_id),
                "rating": round(float(r.rating), 2) if pd.notna(r.rating) else None,
                "votecount": int(r.votecount),
                "image_url": str(r.image_url) if pd.notna(r.image_url) else None,
                "image_sexual": round(float(r.image_sexual), 2) if pd.notna(r.image_sexual) else 0.0,
                "image_violence": round(float(r.image_violence), 2) if pd.notna(r.image_violence) else 0.0,
                "adult_flag": bool(r.has_adult_tags),
                "description": desc,
            }
        )

    points_path = web_data_dir / "points.json"
    neighbors_path = web_data_dir / "neighbors.json"
    clusters_path = web_data_dir / "clusters.json"

    points_path.write_text(json.dumps(points, separators=(",", ":")), encoding="utf-8")
    neighbors_path.write_text(json.dumps(neighbors_map, separators=(",", ":")), encoding="utf-8")
    clusters_src = processed_dir / "clusters.json"
    if clusters_src.exists():
        clusters_path.write_text(clusters_src.read_text(encoding="utf-8"), encoding="utf-8")

    return points_path, neighbors_path, clusters_path


if __name__ == "__main__":
    from src.config import load_config, parse_medium_arg

    cfg = load_config(parse_medium_arg())
    p_path, n_path, c_path = run_export_web(
        interim_dir=cfg.interim_parquet.parent,
        processed_dir=cfg.data_processed,
        web_data_dir=cfg.web_data_dir,
    )
    total_gz = sum(len(gzip.compress(p.read_bytes())) for p in (p_path, n_path, c_path))
    print(f"Exported {p_path.name}, {n_path.name}, {c_path.name} (total gzipped: {total_gz / 1024 / 1024:.2f} MB)")
