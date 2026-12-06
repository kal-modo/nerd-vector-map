"""Module 6: Evaluation (the data science core).

Computes trustworthiness, k-NN tag agreement, cluster purity, silhouette score,
and relation/developer sanity checks across text, tag, taste, and blended
embeddings, plus 2 UMAP settings. Saves `data/processed/eval_results.csv`.
"""

from __future__ import annotations

from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
import umap
from sklearn.manifold import trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from src.config import DATA_INTERIM, DATA_PROCESSED, UMAP_SEED


def knn_tag_agreement(emb: np.ndarray, tag_sets: list[set[str]], k: int = 10, sample_n: int = 2000) -> float:
    """Mean Jaccard similarity of tags between sampled VNs and their k-NN in `emb`."""
    rng = np.random.default_rng(UMAP_SEED)
    idx = rng.choice(len(emb), size=min(sample_n, len(emb)), replace=False)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(emb)
    _, neighbors = nn.kneighbors(emb[idx])

    scores = []
    for i, nbrs in zip(idx, neighbors):
        s_i = tag_sets[i]
        if not s_i:
            continue
        for j in nbrs[1:]:
            s_j = tag_sets[j]
            union = len(s_i | s_j)
            if union > 0:
                scores.append(len(s_i & s_j) / union)
    return float(np.mean(scores)) if scores else 0.0


def cluster_purity_vs_tags(cluster_ids: np.ndarray, tag_sets: list[set[str]]) -> float:
    """Weighted average purity of non-noise clusters against most common tag."""
    total, correct = 0, 0
    for cid in set(cluster_ids):
        if cid < 0:
            continue
        members = np.where(cluster_ids == cid)[0]
        tag_counts: dict[str, int] = {}
        for m in members:
            for t in tag_sets[m]:
                tag_counts[t] = tag_counts.get(t, 0) + 1
        if tag_counts:
            correct += max(tag_counts.values())
            total += len(members)
    return float(correct / total) if total > 0 else 0.0


def relation_closeness(emb: np.ndarray, vns: pd.DataFrame, k: int = 50) -> dict[str, float]:
    """Check how often related VNs (seq/fan) appear within top-k neighbors."""
    id_to_idx = {str(vid): i for i, vid in enumerate(vns["id"])}
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(emb)
    _, neighbors = nn.kneighbors(emb)

    hits, total = 0, 0
    for i, rels in enumerate(vns["relations"]):
        if rels is None:
            continue
        nbr_set = set(neighbors[i][1:])
        for r in rels:
            if isinstance(r, dict) and r.get("type") in {"seq", "fan", "preq"}:
                j = id_to_idx.get(str(r.get("id")))
                if j is not None:
                    total += 1
                    if j in nbr_set:
                        hits += 1
    return {"related_pairs": total, "top50_recall": round(hits / total, 4) if total else 0.0}


def run_evaluate(
    interim_dir: Path = DATA_INTERIM,
    processed_dir: Path = DATA_PROCESSED,
) -> Path:
    """Run comparative evaluation across embedding spaces and UMAP settings."""
    vns = pd.read_parquet(interim_dir / "vns.parquet", columns=["id", "tags", "relations", "olang", "votecount"])
    tag_sets = [
        {t["name"] for t in tags if isinstance(t, dict) and t.get("name")} if tags is not None else set()
        for tags in vns["tags"]
    ]

    blend_path = processed_dir / "embeddings_blend.npy"
    if not blend_path.exists():
        blend_path = processed_dir / "embeddings_blended.npy"

    spaces = {
        "text": np.load(processed_dir / "embeddings_text.npy"),
        "tag": np.load(processed_dir / "embeddings_tag.npy"),
        "taste": np.load(processed_dir / "embeddings_taste.npy"),
        "blend": np.load(blend_path),
    }

    umap_configs = [
        ("umap_nn15_md005", 15, 0.05),
        ("umap_nn25_md010", 25, 0.10),
    ]

    rows = []
    # Evaluate each embedding space with default UMAP (nn=25, md=0.10)
    for name, emb in spaces.items():
        tag_agree = knn_tag_agreement(emb, tag_sets, k=10, sample_n=1500)
        rel_stats = relation_closeness(emb, vns, k=50)
        rows.append(
            {
                "space": name,
                "umap_setting": "original_space",
                "trustworthiness": np.nan,
                "knn_tag_agreement": round(tag_agree, 4),
                "cluster_purity": np.nan,
                "silhouette": np.nan,
                "rel_top50_recall": rel_stats["top50_recall"],
            }
        )

    # Compare 2 UMAP settings on blended embeddings
    blend_emb = spaces["blend"]
    rng = np.random.default_rng(UMAP_SEED)
    sub_idx = rng.choice(len(blend_emb), size=min(3000, len(blend_emb)), replace=False)

    for cfg_name, nn_k, md in umap_configs:
        coords_2d = umap.UMAP(
            n_components=2, metric="cosine", n_neighbors=nn_k, min_dist=md, random_state=UMAP_SEED
        ).fit_transform(blend_emb)
        cids = hdbscan.HDBSCAN(min_cluster_size=40, min_samples=10).fit_predict(coords_2d)

        trust = trustworthiness(blend_emb[sub_idx], coords_2d[sub_idx], n_neighbors=15, metric="cosine")
        valid = cids >= 0
        sil = silhouette_score(coords_2d[valid], cids[valid]) if valid.sum() > 10 and len(set(cids[valid])) > 1 else 0.0
        purity = cluster_purity_vs_tags(cids, tag_sets)
        tag_agree_2d = knn_tag_agreement(coords_2d, tag_sets, k=10, sample_n=1500)

        rows.append(
            {
                "space": "blend",
                "umap_setting": cfg_name,
                "trustworthiness": round(float(trust), 4),
                "knn_tag_agreement": round(tag_agree_2d, 4),
                "cluster_purity": round(purity, 4),
                "silhouette": round(float(sil), 4),
                "rel_top50_recall": np.nan,
            }
        )

    res_df = pd.DataFrame(rows)
    out_path = processed_dir / "eval_results.csv"
    res_df.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    from src.config import load_config, parse_medium_arg

    cfg = load_config(parse_medium_arg())
    p = run_evaluate(interim_dir=cfg.interim_parquet.parent, processed_dir=cfg.data_processed)
    print(pd.read_csv(p).to_string(index=False))
