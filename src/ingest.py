"""Module 1: VNDB ingestion from official database dumps.

Downloads and caches `vndb-db-latest.tar.zst` and `vndb-votes-latest.gz`
from https://dl.vndb.org/dump/, parses the TSV tables using their `.header`
files, and writes `data/raw/*.parquet`.
"""

from __future__ import annotations

import csv
import gzip
import io
import os
import sys
import tarfile
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
import zstandard as zstd
from tqdm import tqdm

DUMP_BASE_URL = "https://dl.vndb.org/dump"
DB_ARCHIVE_NAME = "vndb-db-latest.tar.zst"
VOTES_ARCHIVE_NAME = "vndb-votes-latest.gz"

REQUIRED_TABLES = {
    "vn",
    "vn_titles",
    "tags",
    "tags_vn",
    "vn_relations",
    "releases",
    "releases_vn",
    "releases_titles",
    "releases_producers",
    "producers",
    "images",
}


def download_file(url: str, dest: Path, force: bool = False) -> Path:
    """Download `url` to `dest` with streaming and local caching."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        return dest

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(tmp_dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    tmp_dest.replace(dest)
    return dest


def _unescape_pg_text(val: str) -> str:
    """Unescape PostgreSQL COPY text format escapes."""
    if "\\" not in val:
        return val
    return (
        val.replace("\\\\", "\x00")
        .replace("\\n", "\n")
        .replace("\\r", "\r")
        .replace("\\t", "\t")
        .replace("\x00", "\\")
    )


def parse_pg_tsv(
    stream: io.TextIOBase, columns: list[str]
) -> pd.DataFrame:
    """Parse a PostgreSQL COPY TSV stream (no header, \\N for NULL) into a DataFrame."""
    rows: list[list[str | None]] = []
    n_cols = len(columns)
    for line in stream:
        line = line.rstrip("\r\n")
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) != n_cols:
            # Pad or truncate defensively if malformed, though VNDB dumps are well-formed
            if len(parts) < n_cols:
                parts.extend([r"\N"] * (n_cols - len(parts)))
            else:
                parts = parts[:n_cols]
        parsed = [
            None if p == r"\N" else _unescape_pg_text(p) for p in parts
        ]
        rows.append(parsed)
    return pd.DataFrame(rows, columns=columns)


def extract_db_tables(
    archive_path: Path, raw_dir: Path, tables: Iterable[str] = REQUIRED_TABLES
) -> dict[str, Path]:
    """Stream `vndb-db-latest.tar.zst` and write `data/raw/<table>.parquet`."""
    target_tables = set(tables)
    headers: dict[str, list[str]] = {}
    pending_data: dict[str, bytes] = {}
    outputs: dict[str, Path] = {}

    # Increase CSV field size limit just in case
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

    with open(archive_path, "rb") as f:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(f) as reader:
            with tarfile.open(fileobj=reader, mode="r|*") as tar:
                for member in tar:
                    if not member.isfile() or not member.name.startswith("db/"):
                        continue
                    rel = member.name[len("db/"):]
                    if rel.endswith(".header"):
                        table_name = rel[: -len(".header")]
                        if table_name in target_tables:
                            content = tar.extractfile(member).read().decode("utf-8").strip()
                            headers[table_name] = content.split("\t")
                            if table_name in pending_data:
                                out_path = _write_table_parquet(
                                    table_name,
                                    pending_data.pop(table_name),
                                    headers[table_name],
                                    raw_dir,
                                )
                                outputs[table_name] = out_path
                    else:
                        table_name = rel
                        if table_name in target_tables:
                            raw_bytes = tar.extractfile(member).read()
                            if table_name in headers:
                                out_path = _write_table_parquet(
                                    table_name,
                                    raw_bytes,
                                    headers[table_name],
                                    raw_dir,
                                )
                                outputs[table_name] = out_path
                            else:
                                pending_data[table_name] = raw_bytes

    return outputs


def _write_table_parquet(
    table_name: str, raw_bytes: bytes, columns: list[str], raw_dir: Path
) -> Path:
    text_stream = io.TextIOWrapper(io.BytesIO(raw_bytes), encoding="utf-8", errors="replace")
    df = parse_pg_tsv(text_stream, columns)
    out_path = raw_dir / f"{table_name}.parquet"
    df.to_parquet(out_path, index=False)
    return out_path


def extract_votes(votes_gz_path: Path, raw_dir: Path) -> Path:
    """Parse `vndb-votes-latest.gz` (space-separated: vid uid vote date) into `votes.parquet`."""
    df = pd.read_csv(
        votes_gz_path,
        sep=" ",
        header=None,
        names=["vid", "uid", "vote", "date"],
        dtype={"vid": "string", "uid": "string", "vote": "int16", "date": "string"},
        compression="gzip",
    )
    out_path = raw_dir / "votes.parquet"
    df.to_parquet(out_path, index=False)
    return out_path


def run_ingest(
    raw_dir: Path | str = Path("data/raw"),
    force_download: bool = False,
) -> dict[str, Path]:
    """Run full Module 1 ingestion and return mapping of table name -> parquet path."""
    raw_dir = Path(raw_dir)
    cache_dir = raw_dir / "cache"
    raw_dir.mkdir(parents=True, exist_ok=True)

    db_archive = download_file(
        f"{DUMP_BASE_URL}/{DB_ARCHIVE_NAME}", cache_dir / DB_ARCHIVE_NAME, force=force_download
    )
    votes_archive = download_file(
        f"{DUMP_BASE_URL}/{VOTES_ARCHIVE_NAME}", cache_dir / VOTES_ARCHIVE_NAME, force=force_download
    )

    outputs = extract_db_tables(db_archive, raw_dir, REQUIRED_TABLES)
    outputs["votes"] = extract_votes(votes_archive, raw_dir)
    return outputs


if __name__ == "__main__":
    from src.config import load_config, parse_medium_arg

    medium = parse_medium_arg()
    if medium == "vn":
        out = run_ingest()
        for name, path in sorted(out.items()):
            df = pd.read_parquet(path)
            print(f"{name:20s} -> {len(df):>10,d} rows  ({path})")
    else:
        from src.ingest_anilist import run_ingest_anilist

        cfg = load_config(medium)
        out_path = run_ingest_anilist(medium=medium, raw_dir=cfg.data_raw)
        df = pd.read_parquet(out_path)
        print(f"anilist_{medium:12s} -> {len(df):>10,d} rows  ({out_path})")
