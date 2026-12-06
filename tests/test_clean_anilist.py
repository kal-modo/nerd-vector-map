"""Tests for AniList cleaning into the shared contract."""

from pathlib import Path

import pandas as pd

from src.clean_anilist import run_clean_anilist, strip_html


def test_strip_html():
    assert strip_html("<p>Hello &amp; <i>world!</i><br></p>") == "Hello & world!"
    assert strip_html(None) == ""


def test_run_clean_anilist_shared_contract(tmp_path: Path):
    raw_pq = tmp_path / "anilist_anime.parquet"
    df = pd.DataFrame(
        [
            {
                "anilist_id": 1535,
                "medium": "anime",
                "title_romaji": "Death Note",
                "title_english": "Death Note",
                "title_native": "デスノート",
                "synonyms": ["DN"],
                "format": "TV",
                "status": "FINISHED",
                "description": "<b>A notebook</b> of death.",
                "season": "FALL",
                "season_year": 2006,
                "start_year": 2006,
                "episodes": 37,
                "chapters": None,
                "volumes": None,
                "genres": ["Mystery"],
                "tags": [{"name": "Anti-Hero", "weight": 92}],
                "average_score": 84,
                "popularity": 400000,
                "favourites": 25000,
                "image_url": "https://img/1535.jpg",
                "is_adult": False,
                "site_url": "https://anilist.co/anime/1535",
                "studios": ["MADHOUSE"],
                "authors": [],
                "relations": [{"id": "manga:al30021", "type": "adaptation"}],
            },
            {
                "anilist_id": 999999,
                "medium": "anime",
                "title_romaji": "Obscure No Desc",
                "title_english": None,
                "title_native": None,
                "synonyms": [],
                "format": "OVA",
                "status": "FINISHED",
                "description": "",
                "season": None,
                "season_year": None,
                "start_year": 2001,
                "episodes": 1,
                "chapters": None,
                "volumes": None,
                "genres": [],
                "tags": [],
                "average_score": None,
                "popularity": 5,
                "favourites": 0,
                "image_url": None,
                "is_adult": False,
                "site_url": "https://anilist.co/anime/999999",
                "studios": [],
                "authors": [],
                "relations": [],
            },
        ]
    )
    df.to_parquet(raw_pq, index=False)

    interim_pq = tmp_path / "anime.parquet"
    report_path = tmp_path / "anime_quality_report.json"
    run_clean_anilist("anime", raw_pq, interim_pq, report_path, min_votes_if_no_desc=20, target_top_n=10)

    out = pd.read_parquet(interim_pq)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["id"] == "anime:al1535"
    assert row["description"] == "A notebook of death."
    assert row["rating"] == 8.4
    assert row["votecount"] == 400000
    assert "episodes" in out.columns and "studios" in out.columns
