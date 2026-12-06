"""Tests for multi-medium YAML configuration loading."""

import pytest

from src.config import load_config, parse_medium_arg


def test_load_vn_config():
    cfg = load_config("vn")
    assert cfg.medium == "vn"
    assert cfg.data_source["type"] == "vndb_dump"
    assert cfg.target_top_n == 15000
    assert cfg.use_taste is True
    assert cfg.include_creator is False
    assert cfg.blend_weights == (0.5, 0.25, 0.25)
    assert cfg.umap_seed == 42
    assert cfg.interim_parquet.name == "vns.parquet"


def test_load_anime_and_manga_configs():
    for medium in ("anime", "manga"):
        cfg = load_config(medium)
        assert cfg.medium == medium
        assert cfg.data_source["type"] == "anilist_graphql"
        assert cfg.target_top_n == 15000
        assert cfg.use_taste is False
        assert cfg.include_creator is False
        assert cfg.blend_weights[2] == 0.0
        assert cfg.interim_parquet.name == f"{medium}.parquet"


def test_load_invalid_medium_raises():
    with pytest.raises(ValueError, match="Unknown medium"):
        load_config("invalid_medium")


def test_parse_medium_arg():
    assert parse_medium_arg(["--medium", "anime"]) == "anime"
    assert parse_medium_arg(["--medium", "manga"]) == "manga"
    assert parse_medium_arg([]) == "vn"
