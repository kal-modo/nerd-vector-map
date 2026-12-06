"""Module 3: Text embeddings.

Formats each VN as "{title}. Tags: {top weighted tags}. {description}" and
encodes with sentence-transformers, saving `data/processed/embeddings_text.npy`
aligned to `data/interim/vns.parquet` row order.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import (
    DATA_INTERIM,
    DATA_PROCESSED,
    TEXT_BATCH_SIZE,
    TEXT_MODEL_NAME,
    TEXT_TOP_TAGS,
)


def format_vn_text(
    title: str,
    tags: list[dict] | np.ndarray | None,
    description: str | None,
    top_k: int = TEXT_TOP_TAGS,
    include_title: bool = True,
) -> str:
    """Format a single item's text representation for embedding (no creator names)."""
    tag_names: list[str] = []
    if tags is not None:
        for t in list(tags)[:top_k]:
            name = t.get("name") if isinstance(t, dict) else None
            if name:
                tag_names.append(str(name))
    tags_str = ", ".join(tag_names) if tag_names else "none"
    desc_str = (description or "").strip()
    prefix = f"{title}. " if include_title else ""
    if desc_str:
        return f"{prefix}Tags: {tags_str}. {desc_str}"
    return f"{prefix}Tags: {tags_str}."


def run_embed_text(
    interim_dir: Path = DATA_INTERIM,
    processed_dir: Path = DATA_PROCESSED,
    model_name: str = TEXT_MODEL_NAME,
    batch_size: int = TEXT_BATCH_SIZE,
    interim_parquet: Path | None = None,
    include_title: bool = True,
) -> Path:
    """Generate and save `embeddings_text.npy` aligned to the interim parquet."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    pq_path = interim_parquet or (interim_dir / "vns.parquet")
    vns = pd.read_parquet(pq_path, columns=["title", "tags", "description"])

    texts = [
        format_vn_text(r.title, r.tags, r.description, include_title=include_title)
        for r in vns.itertuples(index=False)
    ]

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    out_path = processed_dir / "embeddings_text.npy"
    np.save(out_path, embeddings)
    return out_path


if __name__ == "__main__":
    from src.config import load_config, parse_medium_arg

    cfg = load_config(parse_medium_arg())
    p = run_embed_text(
        interim_dir=cfg.interim_parquet.parent,
        processed_dir=cfg.data_processed,
        model_name=cfg.text_model_name,
        batch_size=cfg.text_batch_size,
        interim_parquet=cfg.interim_parquet,
        include_title=cfg.include_title,
    )
    arr = np.load(p)
    print(f"Saved {p} with shape {arr.shape}, dtype {arr.dtype}")
