"""JSON schema tests for per-medium web export and manifest."""

import gzip
import json
from pathlib import Path

import pytest

from src.config import ROOT_DIR

WEB_DATA = ROOT_DIR / "web" / "data"


def test_manifest_schema():
    manifest_path = WEB_DATA / "manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "default" in manifest
    assert isinstance(manifest["media"], list) and len(manifest["media"]) >= 1
    for entry in manifest["media"]:
        assert {"id", "label", "path"} <= set(entry.keys())


@pytest.mark.parametrize(
    "medium,rel_dir,extra_keys",
    [
        ("anime", "anime", {"episodes", "studios", "season", "format"}),
        ("vn", ".", {"olang", "length", "developers"}),
    ],
)
def test_medium_web_json_schema(medium: str, rel_dir: str, extra_keys: set[str]):
    base = WEB_DATA / rel_dir
    pts_path = base / "points.json"
    nbr_path = base / "neighbors.json"
    if not pts_path.exists():
        pytest.skip(f"{pts_path} not exported yet")

    # Under 10 MB gzipped
    for p in (pts_path, nbr_path):
        gz_mb = len(gzip.compress(p.read_bytes())) / (1024 * 1024)
        assert gz_mb < 10.0, f"{p} gzipped size {gz_mb:.2f} MB >= 10 MB"

    pts = json.loads(pts_path.read_text(encoding="utf-8"))
    nbrs = json.loads(nbr_path.read_text(encoding="utf-8"))
    assert len(pts) > 0
    required = {"id", "title", "x", "y", "cluster", "votecount", "adult_flag", "tags"}
    assert required <= set(pts[0].keys())
    if medium == "anime":
        assert extra_keys <= set(pts[0].keys())
    assert pts[0]["id"] in nbrs
    assert len(nbrs[pts[0]["id"]]) == 12
