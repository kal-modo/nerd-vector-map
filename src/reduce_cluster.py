"""Module 5: UMAP reduction, HDBSCAN clustering, and TF-IDF cluster labeling.

Outputs:
- `data/processed/coords.parquet` (id, x, y, cluster_id; x/y normalized to [-1, 1])
- `data/processed/clusters.json` (list of {id, label, centroid, size})
"""

from __future__ import annotations

import json
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
import umap
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    DATA_INTERIM,
    DATA_PROCESSED,
    HDBSCAN_MIN_CLUSTER_SIZE,
    HDBSCAN_MIN_SAMPLES,
    UMAP_MIN_DIST,
    UMAP_N_NEIGHBORS,
    UMAP_SEED,
)


def normalize_coords(coords: np.ndarray) -> np.ndarray:
    """Normalize 2D coordinates independently to [-1, 1]."""
    c_min = coords.min(axis=0)
    c_max = coords.max(axis=0)
    span = np.where(c_max - c_min == 0, 1.0, c_max - c_min)
    return (2.0 * (coords - c_min) / span - 1.0).astype(np.float32)


def label_clusters_tfidf(
    vns: pd.DataFrame, cluster_ids: np.ndarray, top_n: int = 3
) -> dict[int, str]:
    """Label each non-noise cluster with its top TF-IDF tag names."""
    docs: list[str] = []
    valid_cids: list[int] = []
    unique_cids = sorted(int(c) for c in set(cluster_ids) if c >= 0)

    for cid in unique_cids:
        mask = cluster_ids == cid
        tag_tokens: list[str] = []
        for tags in vns.loc[mask, "tags"]:
            if tags is None:
                continue
            for t in tags:
                if isinstance(t, dict) and t.get("name"):
                    # Replace spaces with underscores so multi-word tags stay intact
                    tag_tokens.append(str(t["name"]).replace(" ", "_"))
        docs.append(" ".join(tag_tokens))
        valid_cids.append(cid)

    if not docs:
        return {}

    vec = TfidfVectorizer(token_pattern=r"(?u)\S+", lowercase=False)
    tfidf = vec.fit_transform(docs)
    vocab = np.array(vec.get_feature_names_out())

    labels: dict[int, str] = {}
    for i, cid in enumerate(valid_cids):
        row = tfidf[i].toarray().ravel()
        top_idx = row.argsort()[::-1][:top_n]
        top_tags = [vocab[j].replace("_", " ") for j in top_idx if row[j] > 0]
        labels[cid] = " / ".join(top_tags) if top_tags else f"Cluster {cid}"
    return labels


def run_reduce_cluster(
    interim_dir: Path = DATA_INTERIM,
    processed_dir: Path = DATA_PROCESSED,
    n_neighbors: int = UMAP_N_NEIGHBORS,
    min_dist: float = UMAP_MIN_DIST,
    seed: int = UMAP_SEED,
    min_cluster_size: int = HDBSCAN_MIN_CLUSTER_SIZE,
    min_samples: int = HDBSCAN_MIN_SAMPLES,
    interim_parquet: Path | None = None,
) -> tuple[Path, Path]:
    """Run 2D UMAP, 10D UMAP + HDBSCAN, and TF-IDF cluster labeling."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    pq_path = interim_parquet or (interim_dir / "vns.parquet")
    vns = pd.read_parquet(pq_path, columns=["id", "tags"])

    emb_path = processed_dir / "embeddings_blend.npy"
    if not emb_path.exists():
        emb_path = processed_dir / "embeddings_blended.npy"
    emb = np.load(emb_path)

    reducer_2d = umap.UMAP(
        n_components=2,
        metric="cosine",
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=seed,
    )
    coords_2d = normalize_coords(reducer_2d.fit_transform(emb))

    reducer_10d = umap.UMAP(
        n_components=10,
        metric="cosine",
        n_neighbors=n_neighbors,
        min_dist=0.0,
        random_state=seed,
    )
    coords_10d = reducer_10d.fit_transform(emb)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
    )
    cluster_ids = clusterer.fit_predict(coords_10d).astype(np.int32)

    coords_df = pd.DataFrame(
        {
            "id": vns["id"].astype(str),
            "x": coords_2d[:, 0],
            "y": coords_2d[:, 1],
            "cluster_id": cluster_ids,
        }
    )
    coords_path = processed_dir / "coords.parquet"
    coords_df.to_parquet(coords_path, index=False)

    labels = label_clusters_tfidf(vns, cluster_ids)
    clusters_meta = []
    for cid, label in sorted(labels.items()):
        mask = cluster_ids == cid
        centroid = coords_2d[mask].mean(axis=0)
        clusters_meta.append(
            {
                "id": int(cid),
                "label": label,
                "centroid": [round(float(centroid[0]), 5), round(float(centroid[1]), 5)],
                "size": int(mask.sum()),
            }
        )

    clusters_path = processed_dir / "clusters.json"
    clusters_path.write_text(json.dumps(clusters_meta, indent=2), encoding="utf-8")
    return coords_path, clusters_path


if __name__ == "__main__":
    from src.config import load_config, parse_medium_arg

    cfg = load_config(parse_medium_arg())
    cp, clp = run_reduce_cluster(
        interim_dir=cfg.interim_parquet.parent,
        processed_dir=cfg.data_processed,
        n_neighbors=cfg.umap_n_neighbors,
        min_dist=cfg.umap_min_dist,
        seed=cfg.umap_seed,
        min_cluster_size=cfg.hdbscan_min_cluster_size,
        min_samples=cfg.hdbscan_min_samples,
        interim_parquet=cfg.interim_parquet,
    )
    df = pd.read_parquet(cp)
    clusters = json.loads(clp.read_text(encoding="utf-8"))
    noise_pct = float((df["cluster_id"] == -1).mean())
    print(f"Wrote {cp} ({len(df)} rows, noise={noise_pct:.1%}) and {clp} ({len(clusters)} clusters)")
