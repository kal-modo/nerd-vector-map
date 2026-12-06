"""Evaluation suite: held-out tag agreement, relation recall, random baseline,
original-space silhouette, cross-creator check, and ablation table.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

from src.config import DATA_INTERIM, DATA_PROCESSED, ROOT_DIR, UMAP_SEED


def _extract_tag_sets(df: pd.DataFrame) -> list[set[str]]:
    out: list[set[str]] = []
    for tags in df["tags"]:
        s: set[str] = set()
        if tags is not None:
            for t in tags:
                if isinstance(t, dict):
                    tid = t.get("tag_id") or t.get("name")
                    if tid:
                        s.add(str(tid))
        out.append(s)
    return out


def compute_tag_agreement(
    emb: np.ndarray, tag_sets: list[set[str]], k: int = 10, sample_n: int | None = None
) -> float:
    """Mean Jaccard similarity of tags between each item and its top-k cosine neighbors."""
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(emb)), metric="cosine").fit(emb)
    _, indices = nn.kneighbors(emb)
    scores: list[float] = []
    for i, nbrs in enumerate(indices):
        ti = tag_sets[i]
        if not ti:
            continue
        for j in nbrs[1:]:
            tj = tag_sets[j]
            union = len(ti | tj)
            if union > 0:
                scores.append(len(ti & tj) / union)
    return float(np.mean(scores)) if scores else 0.0


knn_tag_agreement = compute_tag_agreement


def cluster_purity_vs_tags(cluster_ids: np.ndarray, tag_sets: list[set[str]]) -> float:
    """Mean dominant-tag purity across non-noise clusters."""
    from collections import Counter

    purities: list[float] = []
    for cid in set(cluster_ids.tolist()):
        if cid < 0:
            continue
        idxs = np.where(cluster_ids == cid)[0]
        counts: Counter[str] = Counter()
        for i in idxs:
            counts.update(tag_sets[i])
        if counts:
            purities.append(counts.most_common(1)[0][1] / len(idxs))
    return float(np.mean(purities)) if purities else 0.0


def compute_relation_recall(
    emb: np.ndarray,
    ids: list[str],
    relations_col: pd.Series,
    k: int = 50,
) -> float:
    """Fraction of related items (sequel/prequel/adaptation/source) found in top-k neighbors."""
    id_to_idx = {vid: idx for idx, vid in enumerate(ids)}
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(emb)), metric="cosine").fit(emb)
    _, indices = nn.kneighbors(emb)
    recalls: list[float] = []
    for i, rels in enumerate(relations_col):
        if rels is None or len(rels) == 0:
            continue
        target_indices = set()
        for r in rels:
            if isinstance(r, dict):
                rid = r.get("id") or r.get("vid")
                if rid in id_to_idx and id_to_idx[rid] != i:
                    target_indices.add(id_to_idx[rid])
        if not target_indices:
            continue
        nbr_set = set(indices[i][1:].tolist())
        recalls.append(len(target_indices & nbr_set) / len(target_indices))
    return float(np.mean(recalls)) if recalls else 0.0


def compute_heldout_tag_agreement(
    emb: np.ndarray,
    tag_sets: list[set[str]],
    k: int = 10,
    holdout_frac: float = 0.3,
    seed: int = UMAP_SEED,
) -> float:
    """Evaluate neighbor tag agreement on a random 30% held-out subset of tags."""
    rng = np.random.default_rng(seed)
    heldout: list[set[str]] = []
    for ts in tag_sets:
        if len(ts) < 2:
            heldout.append(set())
            continue
        sorted_ts = sorted(ts)
        n_hold = max(1, int(round(len(sorted_ts) * holdout_frac)))
        chosen = set(rng.choice(sorted_ts, size=n_hold, replace=False).tolist())
        heldout.append(chosen)
    return compute_tag_agreement(emb, heldout, k=k)


def compute_random_baseline(
    df: pd.DataFrame,
    tag_sets: list[set[str]],
    k: int = 10,
    rel_k: int = 50,
    seed: int = UMAP_SEED,
) -> dict[str, float]:
    """Expected metric values for uniform random neighbor selection."""
    rng = np.random.default_rng(seed)
    n = len(df)
    ids = df["id"].astype(str).tolist()
    id_to_idx = {vid: idx for idx, vid in enumerate(ids)}

    tag_scores: list[float] = []
    for i in range(min(n, 2000)):
        ti = tag_sets[i]
        if not ti:
            continue
        nbrs = rng.choice(n, size=min(k, n), replace=False)
        for j in nbrs:
            if j == i:
                continue
            tj = tag_sets[j]
            u = len(ti | tj)
            if u > 0:
                tag_scores.append(len(ti & tj) / u)

    rel_recalls: list[float] = []
    for i, rels in enumerate(df["relations"]):
        if rels is None or len(rels) == 0:
            continue
        targets = {
            id_to_idx[r.get("id") or r.get("vid")]
            for r in rels
            if isinstance(r, dict) and (r.get("id") or r.get("vid")) in id_to_idx
        }
        targets.discard(i)
        if not targets:
            continue
        nbrs = set(rng.choice(n, size=min(rel_k, n), replace=False).tolist())
        rel_recalls.append(len(targets & nbrs) / len(targets))

    return {
        "tag_agreement@10": float(np.mean(tag_scores)) if tag_scores else 0.0,
        "heldout_tag@10": float(np.mean(tag_scores)) if tag_scores else 0.0,
        "relation_recall@50": float(np.mean(rel_recalls)) if rel_recalls else 0.0,
        "silhouette_orig": 0.0,
    }


def compute_original_silhouette(
    emb: np.ndarray,
    cluster_ids: np.ndarray,
    sample_size: int = 5000,
    seed: int = UMAP_SEED,
) -> float:
    """Silhouette score in the ORIGINAL embedding space (excluding HDBSCAN noise -1)."""
    mask = cluster_ids >= 0
    if mask.sum() < 10 or len(set(cluster_ids[mask].tolist())) < 2:
        return 0.0
    emb_valid = emb[mask]
    labels_valid = cluster_ids[mask]
    if len(emb_valid) > sample_size:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(emb_valid), size=sample_size, replace=False)
        emb_valid = emb_valid[idx]
        labels_valid = labels_valid[idx]
    return float(silhouette_score(emb_valid, labels_valid, metric="cosine"))


def compute_cross_creator_fraction(
    df: pd.DataFrame, emb: np.ndarray, top_n: int = 20, k: int = 10
) -> float | None:
    """For top_n popular titles, fraction of top-k neighbors by a DIFFERENT creator."""
    creator_col = next((c for c in ("studios", "authors", "developers") if c in df.columns), None)
    if creator_col is None:
        return None

    creators: list[set[str]] = []
    for val in df[creator_col]:
        if val is None:
            creators.append(set())
        else:
            creators.append({str(x) for x in list(val) if x})

    pop_idx = df["votecount"].fillna(0).sort_values(ascending=False).head(top_n).index.tolist()
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(emb)), metric="cosine").fit(emb)
    _, indices = nn.kneighbors(emb[pop_idx])

    fracs: list[float] = []
    for row_i, nbrs in zip(pop_idx, indices):
        ci = creators[row_i]
        if not ci:
            continue
        diff = sum(1 for j in nbrs[1:] if not (ci & creators[j]))
        fracs.append(diff / max(1, len(nbrs) - 1))
    return float(np.mean(fracs)) if fracs else None


def run_evaluate(
    interim_dir: Path = DATA_INTERIM,
    processed_dir: Path = DATA_PROCESSED,
    interim_parquet: Path | None = None,
    medium: str = "vn",
    docs_dir: Path | None = None,
) -> Path:
    """Run full evaluation suite and save eval_results.csv + docs/results_{medium}.md."""
    pq_path = interim_parquet or (interim_dir / "vns.parquet")
    df = pd.read_parquet(pq_path)
    tag_sets = _extract_tag_sets(df)
    ids = df["id"].astype(str).tolist()

    coords_path = processed_dir / "coords.parquet"
    cluster_ids = (
        pd.read_parquet(coords_path)["cluster_id"].to_numpy()
        if coords_path.exists()
        else np.full(len(df), -1, dtype=np.int32)
    )

    variants: list[tuple[str, Path]] = [
        ("text_only", processed_dir / "embeddings_text.npy"),
        ("tag_only", processed_dir / "embeddings_tag.npy"),
        ("text+tag", processed_dir / "embeddings_blended.npy"),
    ]
    if (processed_dir / "embeddings_taste.npy").exists() and medium == "vn":
        variants[-1] = ("text+tag+taste", processed_dir / "embeddings_blended.npy")

    rows: list[dict[str, Any]] = []
    rand = compute_random_baseline(df, tag_sets)
    rows.append({"variant": "random_baseline", **rand, "cross_creator@10": None})

    for name, path in variants:
        if not path.exists():
            continue
        emb = np.load(path)
        rows.append(
            {
                "variant": name,
                "tag_agreement@10": round(compute_tag_agreement(emb, tag_sets, k=10), 4),
                "heldout_tag@10": round(compute_heldout_tag_agreement(emb, tag_sets, k=10), 4),
                "relation_recall@50": round(compute_relation_recall(emb, ids, df["relations"], k=50), 4),
                "silhouette_orig": round(compute_original_silhouette(emb, cluster_ids), 4),
                "cross_creator@10": (
                    round(cc, 4)
                    if (cc := compute_cross_creator_fraction(df, emb, top_n=20, k=10)) is not None
                    else None
                ),
            }
        )

    res_df = pd.DataFrame(rows)
    out_path = processed_dir / "eval_results.csv"
    res_df.to_csv(out_path, index=False)

    out_docs = docs_dir or (ROOT_DIR / "docs")
    out_docs.mkdir(parents=True, exist_ok=True)
    md_path = out_docs / f"results_{medium}.md"
    md_lines = [
        f"# Evaluation Results ({medium})",
        "",
        f"- Items evaluated: {len(df):,}",
        "- Metrics: `tag_agreement@10` (mean Jaccard over k=10 cosine neighbors), "
        "`heldout_tag@10` (30% held-out tags), `relation_recall@50` (sequels/adaptations in top-50), "
        "`silhouette_orig` (cosine silhouette in original embedding space), "
        "`cross_creator@10` (fraction of top-10 neighbors from a different creator for top-20 popular titles).",
        "",
    ]
    cols = list(res_df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    body = [
        "| " + " | ".join("N/A" if pd.isna(row[c]) else str(row[c]) for c in cols) + " |"
        for _, row in res_df.iterrows()
    ]
    md_lines.extend([header, sep, *body, ""])
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return out_path


if __name__ == "__main__":
    from src.config import load_config, parse_medium_arg

    cfg = load_config(parse_medium_arg())
    p = run_evaluate(
        interim_dir=cfg.interim_parquet.parent,
        processed_dir=cfg.data_processed,
        interim_parquet=cfg.interim_parquet,
        medium=cfg.medium,
    )
    print(pd.read_csv(p).to_string(index=False))
