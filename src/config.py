"""Shared configuration loader for the multi-medium pipeline."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
VALID_MEDIA = ("vn", "anime", "manga")


@dataclass(frozen=True)
class MediumConfig:
    """Typed configuration for a single medium (vn, anime, manga)."""

    medium: str
    data_source: dict[str, Any]
    min_votes_if_no_desc: int
    target_top_n: int
    max_tags: int
    text_model_name: str
    text_top_tags: int
    text_batch_size: int
    include_title: bool
    include_creator: bool
    text_template: str
    tag_svd_dim: int
    taste_svd_dim: int
    min_taste_votes: int
    use_taste: bool
    blend_weights: tuple[float, float, float]
    umap_n_neighbors: int
    umap_min_dist: float
    umap_seed: int
    hdbscan_min_cluster_size: int
    hdbscan_min_samples: int
    data_raw: Path
    interim_parquet: Path
    quality_report: Path
    data_processed: Path
    web_data_dir: Path


def load_config(medium: str | None = None) -> MediumConfig:
    """Load YAML config for the given medium (defaults to MEDIUM env or 'vn')."""
    selected = (medium or os.environ.get("MEDIUM") or "vn").strip().lower()
    if selected not in VALID_MEDIA:
        raise ValueError(f"Unknown medium '{selected}'. Expected one of {VALID_MEDIA}.")

    cfg_path = CONFIG_DIR / f"{selected}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cleaning = raw["cleaning"]
    text_emb = raw["text_embedding"]
    tt_emb = raw["tag_taste_embedding"]
    bw = tt_emb["blend_weights"]
    umap_cfg = raw["umap"]
    hdb_cfg = raw["hdbscan"]
    paths = raw["paths"]

    return MediumConfig(
        medium=raw["medium"],
        data_source=raw["data_source"],
        min_votes_if_no_desc=int(cleaning["min_votes_if_no_desc"]),
        target_top_n=int(cleaning["target_top_n"]),
        max_tags=int(cleaning["max_tags"]),
        text_model_name=str(text_emb["model_name"]),
        text_top_tags=int(text_emb["top_tags"]),
        text_batch_size=int(text_emb["batch_size"]),
        include_title=bool(text_emb.get("include_title", True)),
        include_creator=bool(text_emb.get("include_creator", False)),
        text_template=str(text_emb["template"]),
        tag_svd_dim=int(tt_emb["tag_svd_dim"]),
        taste_svd_dim=int(tt_emb["taste_svd_dim"]),
        min_taste_votes=int(tt_emb["min_taste_votes"]),
        use_taste=bool(tt_emb.get("use_taste", False)),
        blend_weights=(float(bw["text"]), float(bw["tag"]), float(bw["taste"])),
        umap_n_neighbors=int(umap_cfg["n_neighbors"]),
        umap_min_dist=float(umap_cfg["min_dist"]),
        umap_seed=int(umap_cfg["seed"]),
        hdbscan_min_cluster_size=int(hdb_cfg["min_cluster_size"]),
        hdbscan_min_samples=int(hdb_cfg["min_samples"]),
        data_raw=ROOT_DIR / paths["raw_dir"],
        interim_parquet=ROOT_DIR / paths["interim_parquet"],
        quality_report=ROOT_DIR / paths["quality_report"],
        data_processed=ROOT_DIR / paths["processed_dir"],
        web_data_dir=ROOT_DIR / paths["web_data_dir"],
    )


def parse_medium_arg(argv: list[str] | None = None) -> str:
    """Parse --medium CLI flag (falling back to MEDIUM env or 'vn')."""
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument(
        "--medium",
        default=os.environ.get("MEDIUM", "vn"),
        choices=VALID_MEDIA,
        help="Target medium (vn, anime, manga).",
    )
    args, _ = parser.parse_known_args(argv)
    return args.medium


# Backward-compatible module-level defaults (loaded from default medium)
_DEFAULT = load_config()
DATA_RAW = _DEFAULT.data_raw
DATA_INTERIM = _DEFAULT.interim_parquet.parent
DATA_PROCESSED = _DEFAULT.data_processed
MIN_VOTES_IF_NO_DESC = _DEFAULT.min_votes_if_no_desc
TARGET_TOP_VNS = _DEFAULT.target_top_n
MAX_TAGS_PER_VN = _DEFAULT.max_tags
TEXT_MODEL_NAME = _DEFAULT.text_model_name
TEXT_TOP_TAGS = _DEFAULT.text_top_tags
TEXT_BATCH_SIZE = _DEFAULT.text_batch_size
TAG_SVD_DIM = _DEFAULT.tag_svd_dim
TASTE_SVD_DIM = _DEFAULT.taste_svd_dim
MIN_TASTE_VOTES = _DEFAULT.min_taste_votes
BLEND_WEIGHTS = _DEFAULT.blend_weights
UMAP_N_NEIGHBORS = _DEFAULT.umap_n_neighbors
UMAP_MIN_DIST = _DEFAULT.umap_min_dist
UMAP_SEED = _DEFAULT.umap_seed
HDBSCAN_MIN_CLUSTER_SIZE = _DEFAULT.hdbscan_min_cluster_size
HDBSCAN_MIN_SAMPLES = _DEFAULT.hdbscan_min_samples
