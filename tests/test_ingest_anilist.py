"""Tests for AniList GraphQL ingester."""

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from src.ingest_anilist import _flatten_media, run_ingest_anilist


def _sample_item(anilist_id: int = 1535) -> dict:
    return {
        "id": anilist_id,
        "title": {"romaji": "Death Note", "english": "Death Note", "native": "デスノート"},
        "synonyms": ["DN"],
        "format": "TV",
        "status": "FINISHED",
        "description": "A high school student discovers a supernatural notebook.",
        "season": "FALL",
        "seasonYear": 2006,
        "startDate": {"year": 2006, "month": 10, "day": 4},
        "episodes": 37,
        "chapters": None,
        "volumes": None,
        "genres": ["Mystery", "Psychological", "Thriller"],
        "tags": [
            {"name": "Anti-Hero", "rank": 92, "isMediaSpoiler": False, "isGeneralSpoiler": False},
            {"name": "Secret Spoiler", "rank": 80, "isMediaSpoiler": True, "isGeneralSpoiler": False},
        ],
        "averageScore": 84,
        "popularity": 400000,
        "favourites": 25000,
        "coverImage": {"extraLarge": "https://img.anilist.co/1535.jpg", "large": None},
        "isAdult": False,
        "siteUrl": "https://anilist.co/anime/1535",
        "studios": {"nodes": [{"name": "MADHOUSE"}]},
        "staff": {"edges": [{"role": "Original Creator", "node": {"name": {"full": "Tsugumi Ohba"}}}]},
        "relations": {"edges": [{"relationType": "ADAPTATION", "node": {"id": 30021, "type": "MANGA"}}]},
    }


def test_flatten_media_filters_spoilers_and_formats_relations():
    flat = _flatten_media(_sample_item(), "anime")
    assert flat["anilist_id"] == 1535
    assert flat["medium"] == "anime"
    assert flat["studios"] == ["MADHOUSE"]
    assert flat["tags"] == [{"name": "Anti-Hero", "weight": 92}]
    assert flat["relations"] == [{"id": "manga:al30021", "type": "adaptation"}]


def test_run_ingest_anilist_caches_and_writes_parquet(tmp_path: Path):
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"X-RateLimit-Remaining": "50"}
    mock_resp.json.return_value = {
        "data": {
            "Page": {
                "pageInfo": {"currentPage": 1, "hasNextPage": False, "lastPage": 1},
                "media": [_sample_item(1535), _sample_item(16498)],
            }
        }
    }
    mock_session = MagicMock()
    mock_session.post.return_value = mock_resp

    out_path = run_ingest_anilist("anime", tmp_path, max_records=10, session=mock_session)
    assert out_path.exists()
    df = pd.read_parquet(out_path)
    assert len(df) == 2
    assert (tmp_path / "cache" / "anilist_anime" / "page_0001.json").exists()

    # Second run should use cache without calling session.post again
    mock_session.post.reset_mock()
    run_ingest_anilist("anime", tmp_path, max_records=10, session=mock_session)
    mock_session.post.assert_not_called()
