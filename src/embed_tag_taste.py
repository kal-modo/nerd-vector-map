"""Module 4: Tag and taste embeddings + weighted blend.

Builds:
1. Tag vector: weighted tag-VN sparse matrix reduced with TruncatedSVD.
2. Taste vector: user x VN sparse matrix (from data/raw/votes.parquet) reduced
   with TruncatedSVD; VNs with fewer than MIN_TASTE_VOTES fall back to zero.
3. Blended vector: L2-normalized weighted concatenation of text + tag + taste,
   saved to `data/processed/embeddings_blended.npy`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from src.config import (
    BLEND_WEIGHTS,
    DATA_INTERIM,
    DATA_PROCESSED,
    DATA_RAW,
    MIN_TASTE_VOTES,
    TAG_SVD_DIM,
    TASTE_SVD_DIM,
)


def build_tag_embeddings(vns: pd.DataFrame, n_components: int = TAG_SVD_DIM) -> np.ndarray:
    """Build L2-normalized TruncatedSVD tag embeddings aligned to `vns`."""
    tag_to_idx: dict[str, int] = {}
    rows, cols, vals = [], [], []

    for row_idx, tags in enumerate(vns["tags"]):
        if tags is None:
            continue
        for t in tags:
            if not isinstance(t, dict):
                continue
            tid = t.get("tag_id") or t.get("name")
            w = float(t.get("weight", 0.0))
            if not tid or w <= 0:
                continue
            col_idx = tag_to_idx.setdefault(tid, len(tag_to_idx))
            rows.append(row_idx)
            cols.append(col_idx)
            vals.append(w)

    mat = csr_matrix((vals, (rows, cols)), shape=(len(vns), len(tag_to_idx)), dtype=np.float32)
    dim = min(n_components, max(1, mat.shape[1] - 1))
    svd = TruncatedSVD(n_components=dim, random_state=42)
    emb = svd.fit_transform(mat).astype(np.float32)
    return normalize(emb, norm="l2", axis=1).astype(np.float32)


def build_taste_embeddings(
    vns: pd.DataFrame,
    votes_path: Path,
    n_components: int = TASTE_SVD_DIM,
    min_votes: int = MIN_TASTE_VOTES,
) -> np.ndarray:
    """Build L2-normalized item-factor taste embeddings from user votes."""
    n_vns = len(vns)
    if not votes_path.exists():
        return np.zeros((n_vns, n_components), dtype=np.float32)

    # Map VN ids (e.g. 'v17') -> numeric id string ('17') used in votes.parquet
    vid_num_to_row = {
        str(vid).lstrip("v"): idx for idx, vid in enumerate(vns["id"])
    }

    votes = pd.read_parquet(votes_path, columns=["vid", "uid", "vote"])
    votes["vid_str"] = votes["vid"].astype(str)
    votes = votes[votes["vid_str"].isin(vid_num_to_row)].copy()
    if votes.empty:
        return np.zeros((n_vns, n_components), dtype=np.float32)

    # Filter to VNs with at least min_votes
    vn_counts = votes["vid_str"].value_counts()
    eligible_vids = set(vn_counts[vn_counts >= min_votes].index)
    votes = votes[votes["vid_str"].isin(eligible_vids)].copy()
    if votes.empty:
        return np.zeros((n_vns, n_components), dtype=np.float32)

    # Center votes per user (implicit/explicit taste signal)
    user_means = votes.groupby("uid")["vote"].transform("mean")
    centered = (votes["vote"].astype(np.float32) - user_means.astype(np.float32)).to_numpy()

    row_idx = votes["vid_str"].map(vid_num_to_row).to_numpy(dtype=np.int32)
    uid_codes, _ = pd.factorize(votes["uid"])
    col_idx = uid_codes.astype(np.int32)

    # Item x User sparse matrix so TruncatedSVD gives item vectors directly
    mat = csr_matrix((centered, (row_idx, col_idx)), shape=(n_vns, int(col_idx.max()) + 1), dtype=np.float32)
    dim = min(n_components, max(1, mat.shape[1] - 1))
    svd = TruncatedSVD(n_components=dim, random_state=42)
    emb = svd.fit_transform(mat).astype(np.float32)
    return normalize(emb, norm="l2", axis=1).astype(np.float32)


def blend_embeddings(
    text_emb: np.ndarray,
    tag_emb: np.ndarray,
    taste_emb: np.ndarray,
    weights: tuple[float, float, float] = BLEND_WEIGHTS,
) -> np.ndarray:
    """Weighted concatenation of L2-normalized embeddings, re-normalized per row."""
    w_text, w_tag, w_taste = weights
    t1 = normalize(text_emb, norm="l2", axis=1) * np.sqrt(w_text)
    t2 = normalize(tag_emb, norm="l2", axis=1) * np.sqrt(w_tag)
    t3 = normalize(taste_emb, norm="l2", axis=1) * np.sqrt(w_taste)
    concat = np.hstack([t1, t2, t3]).astype(np.float32)
    return normalize(concat, norm="l2", axis=1).astype(np.float32)


def run_embed_tag_taste(
    raw_dir: Path = DATA_RAW,
    interim_dir: Path = DATA_INTERIM,
    processed_dir: Path = DATA_PROCESSED,
    interim_parquet: Path | None = None,
    use_taste: bool = True,
    weights: tuple[float, float, float] = BLEND_WEIGHTS,
) -> Path:
    """Generate tag, (optional) taste, and blended embeddings."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    pq_path = interim_parquet or (interim_dir / "vns.parquet")
    vns = pd.read_parquet(pq_path, columns=["id", "tags"])
    text_emb = np.load(processed_dir / "embeddings_text.npy")

    tag_emb = build_tag_embeddings(vns)
    np.save(processed_dir / "embeddings_tag.npy", tag_emb)
    if use_taste:
        taste_emb = build_taste_embeddings(vns, raw_dir / "votes.parquet")
        np.save(processed_dir / "embeddings_taste.npy", taste_emb)
    else:
        taste_emb = np.zeros((len(vns), 1), dtype=np.float32)

    blended = blend_embeddings(text_emb, tag_emb, taste_emb, weights=weights)
    out_path = processed_dir / "embeddings_blended.npy"
    np.save(out_path, blended)
    return out_path


if __name__ == "__main__":
    from src.config import load_config, parse_medium_arg

    cfg = load_config(parse_medium_arg())
    p = run_embed_tag_taste(
        raw_dir=cfg.data_raw,
        interim_dir=cfg.interim_parquet.parent,
        processed_dir=cfg.data_processed,
        interim_parquet=cfg.interim_parquet,
        use_taste=cfg.use_taste,
        weights=cfg.blend_weights,
    )
    arr = np.load(p)
    print(f"Saved {p} with shape {arr.shape}, dtype {arr.dtype}")
