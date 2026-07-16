"""
Download-and-process pipeline for fmftp movies.

Maintains a global SQLite queue (topClips.db by default) that tracks every
movie fetched from the fmftp API, separate from the per-clip tracking.db used
by the extraction pipeline. Status lifecycle:
    queued -> downloading -> downloaded -> processing -> processed
                                                      -> failed
"""
import json
import logging
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import requests

from . import tracking
from .pipeline import extract_excitement_clips
from .social_scheduler import DEFAULT_DAYS_OF_WEEK, TIME_SLOTS, schedule_pending_clips

logger = logging.getLogger("movie_excitement_extractor")

GLOBAL_DB_PATH = "topClips.db"
DOWNLOAD_DIR = os.path.join("assets", "download")

_API_BASE = "https://fmftp.net/api"
_MOVIE_URL = f"{_API_BASE}/movies/{{movie_id}}"
_MOVIE_LIST_URL = f"{_API_BASE}/movies"
_STREAM_URL = f"{_API_BASE}/stream/video/stream?type=movies&id={{movie_id}}"

# Default catalogue to pull from when auto-picking the next movie
DEFAULT_LIBRARY = 1
DEFAULT_SORT = "release_date"
DEFAULT_FIELDS = "id,title,genre,year,release_date"

_GLOBAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS movies (
    id          INTEGER PRIMARY KEY,
    title       TEXT    NOT NULL,
    genre       TEXT,
    year        INTEGER,
    release_date TEXT,
    local_path  TEXT,
    status      TEXT    NOT NULL DEFAULT 'queued'
                CHECK(status IN ('queued','downloading','downloaded','processing','processed','failed')),
    error_msg   TEXT,
    queued_at   TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS scan_state (
    library     INTEGER NOT NULL,
    sort        TEXT    NOT NULL,
    last_page   INTEGER NOT NULL DEFAULT 1,
    updated_at  TEXT    NOT NULL,
    PRIMARY KEY (library, sort)
);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_global_connection(db_path: str = GLOBAL_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_GLOBAL_SCHEMA)
    conn.commit()
    return conn


def _set_status(
    conn: sqlite3.Connection,
    movie_id: int,
    status: str,
    error_msg: str = None,
    local_path: str = None,
) -> None:
    fields = {"status": status, "updated_at": _now_iso()}
    if error_msg is not None:
        fields["error_msg"] = error_msg
    if local_path is not None:
        fields["local_path"] = local_path
    set_clause = ", ".join(f"{k}=?" for k in fields)
    conn.execute(f"UPDATE movies SET {set_clause} WHERE id=?", (*fields.values(), movie_id))
    conn.commit()


def fetch_movie_metadata(movie_id: int) -> Dict[str, Any]:
    """Return metadata dict for a single fmftp movie ID."""
    url = _MOVIE_URL.format(movie_id=movie_id)
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    if "title" not in data:
        raise ValueError(f"Movie {movie_id} not found or API returned no title.")
    return data


def _resolve_download_url(movie_id: int) -> str:
    """Follow the 302 from the stream endpoint and return the direct MP4 URL."""
    url = _STREAM_URL.format(movie_id=movie_id)
    resp = requests.get(url, allow_redirects=False, timeout=15)
    if resp.status_code not in (301, 302, 303, 307, 308):
        raise RuntimeError(
            f"Stream endpoint returned HTTP {resp.status_code}, expected a redirect."
        )
    location = resp.headers.get("Location", "")
    if location.startswith("//"):
        location = "https:" + location
    return location


def _safe_dirname(name: str) -> str:
    return re.sub(r"[^\w\-.]", "_", name).strip("_")


def _write_file_info(movie_dir: str, meta: Dict[str, Any]) -> None:
    """Write a file_info.json sibling so the caption generator can find movie metadata."""
    genre_raw = meta.get("genre") or ""
    genre_list = [g.strip() for g in genre_raw.split(",") if g.strip()]
    info = {
        "contentType": "movie",
        "movieName": meta.get("title", ""),
        "year": str(meta.get("year", "")),
        "genre": genre_list,
        "imdbRating": meta.get("online_rating"),
        "description": "",
        "casts": "",
    }
    path = os.path.join(movie_dir, "file_info.json")
    with open(path, "w") as f:
        json.dump(info, f, indent=2)


def queue_movie(movie_id: int, db_path: str = GLOBAL_DB_PATH) -> Dict[str, Any]:
    """
    Fetch metadata from the API and insert the movie into the global DB if it
    isn't already tracked. Returns the metadata dict regardless.
    """
    meta = fetch_movie_metadata(movie_id)
    conn = get_global_connection(db_path)
    try:
        existing = conn.execute(
            "SELECT id, status FROM movies WHERE id=?", (movie_id,)
        ).fetchone()
        if existing:
            logger.info(
                f"Movie {movie_id} already in global DB (status: {existing['status']})."
            )
            return meta
        conn.execute(
            """
            INSERT INTO movies (id, title, genre, year, release_date, status, queued_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)
            """,
            (
                movie_id,
                meta.get("title", ""),
                meta.get("genre"),
                meta.get("year"),
                meta.get("release_date"),
                _now_iso(),
                _now_iso(),
            ),
        )
        conn.commit()
        logger.info(f"Queued movie {movie_id}: {meta.get('title')}")
    finally:
        conn.close()
    return meta


def _get_last_page(conn: sqlite3.Connection, library: int, sort: str) -> int:
    row = conn.execute(
        "SELECT last_page FROM scan_state WHERE library=? AND sort=?", (library, sort)
    ).fetchone()
    return row["last_page"] if row else 1


def _set_last_page(conn: sqlite3.Connection, library: int, sort: str, page: int) -> None:
    conn.execute(
        """
        INSERT INTO scan_state (library, sort, last_page, updated_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(library, sort) DO UPDATE SET last_page=excluded.last_page, updated_at=excluded.updated_at
        """,
        (library, sort, page, _now_iso()),
    )
    conn.commit()


def pick_next_movie_id(
    db_path: str = GLOBAL_DB_PATH,
    library: int = DEFAULT_LIBRARY,
    sort: str = DEFAULT_SORT,
) -> Optional[int]:
    """
    Page through the fmftp catalogue and return the first movie ID that isn't
    already tracked in the global DB (or previously failed). Resumes from the
    last page scanned for this (library, sort) instead of restarting at page 1,
    so once the whole catalogue has been seen, later runs cheaply pick up only
    the new pages fmftp adds over time instead of re-scanning everything.
    Returns None when no new movie is found through the end of the catalogue.
    """
    conn = get_global_connection(db_path)
    try:
        known_ids = {
            row[0]
            for row in conn.execute("SELECT id FROM movies").fetchall()
        }
        page = _get_last_page(conn, library, sort)
    finally:
        conn.close()

    while True:
        resp = requests.get(
            _MOVIE_LIST_URL,
            params={
                "library": library,
                "sort": sort,
                "fields": DEFAULT_FIELDS,
                "limit": 50,
                "page": page,
            },
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
        movies = data.get("data", [])
        if not movies:
            conn = get_global_connection(db_path)
            try:
                _set_last_page(conn, library, sort, page)
            finally:
                conn.close()
            return None
        for movie in movies:
            mid = movie.get("id")
            if mid and mid not in known_ids:
                conn = get_global_connection(db_path)
                try:
                    _set_last_page(conn, library, sort, page)
                finally:
                    conn.close()
                return mid
        if page >= data.get("pages", 1):
            conn = get_global_connection(db_path)
            try:
                _set_last_page(conn, library, sort, page)
            finally:
                conn.close()
            return None
        page += 1


def download_movie(
    movie_id: int,
    meta: Dict[str, Any],
    db_path: str = GLOBAL_DB_PATH,
    download_dir: str = DOWNLOAD_DIR,
) -> str:
    """
    Stream-download the movie file into assets/download/{title}_{id}/.
    Writes a sibling file_info.json for caption generation.
    Returns the local file path.
    """
    title = meta.get("title", f"movie_{movie_id}")
    movie_dir = os.path.join(download_dir, f"{_safe_dirname(title)}_{movie_id}")
    os.makedirs(movie_dir, exist_ok=True)

    local_path = os.path.join(movie_dir, f"{_safe_dirname(title)}.mp4")

    if os.path.exists(local_path):
        logger.info(f"File already exists at {local_path}, skipping download.")
        conn = get_global_connection(db_path)
        try:
            _set_status(conn, movie_id, "downloaded", local_path=local_path)
        finally:
            conn.close()
        _write_file_info(movie_dir, meta)
        return local_path

    url = _resolve_download_url(movie_id)
    logger.info(f"Downloading '{title}' from {url}")

    conn = get_global_connection(db_path)
    try:
        _set_status(conn, movie_id, "downloading")
    finally:
        conn.close()

    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    downloaded = 0

    with open(local_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded / total * 100
                    print(
                        f"\r  {title}: {downloaded/1e6:.0f}/{total/1e6:.0f} MB ({pct:.1f}%)",
                        end="",
                        flush=True,
                    )
    print()

    conn = get_global_connection(db_path)
    try:
        _set_status(conn, movie_id, "downloaded", local_path=local_path)
    finally:
        conn.close()

    _write_file_info(movie_dir, meta)
    return local_path


def run_pipeline(
    movie_id: int,
    global_db: str = GLOBAL_DB_PATH,
    download_dir: str = DOWNLOAD_DIR,
    tracking_db: str = tracking.DEFAULT_DB_PATH,
    n: int = 5,
    t: float = 90.0,
) -> None:
    """
    Full pipeline for one fmftp movie ID:
      [1/4] fetch metadata + queue in global DB
      [2/4] download movie file
      [3/4] extract excitement clips (extract_excitement_clips)
      [4/4] schedule produced clips to Facebook (schedule_pending_clips)
    """
    conn = get_global_connection(global_db)
    try:
        existing = conn.execute(
            "SELECT status FROM movies WHERE id=?", (movie_id,)
        ).fetchone()
        if existing and existing["status"] == "processed":
            print(f"Movie {movie_id} is already processed — skipping.")
            return
    finally:
        conn.close()

    # [1/4] Queue
    print(f"[1/4] Fetching metadata for movie ID {movie_id}...")
    meta = queue_movie(movie_id, db_path=global_db)
    title = meta.get("title", f"movie_{movie_id}")
    print(f"      Title: {title}")

    # [2/4] Download
    print(f"[2/4] Downloading...")
    local_path = download_movie(movie_id, meta, db_path=global_db, download_dir=download_dir)
    print(f"      Saved to: {local_path}")

    # [3/4] Extract clips
    print(f"[3/4] Extracting excitement clips...")
    conn = get_global_connection(global_db)
    try:
        _set_status(conn, movie_id, "processing")
    finally:
        conn.close()

    try:
        result = extract_excitement_clips(
            movie_path=local_path,
            n=n,
            t=t,
            tracking_db_path=tracking_db,
        )
    except Exception as exc:
        conn = get_global_connection(global_db)
        try:
            _set_status(conn, movie_id, "failed", error_msg=str(exc))
        finally:
            conn.close()
        raise

    actual_n = result.get("actual_n", 0)
    log_file = result.get("log_file", "")
    print(f"      Produced {actual_n} clip(s). Log: {log_file}")

    # [4/4] Schedule
    movie_basename = os.path.splitext(os.path.basename(local_path))[0]
    path_filter = os.path.join("output", movie_basename)
    print(f"[4/4] Scheduling clips (filter: '{path_filter}') to Facebook...")
    try:
        scheduled = schedule_pending_clips(
            db_path=tracking_db,
            platform="facebook",
            days_of_week=DEFAULT_DAYS_OF_WEEK,
            time_slots=TIME_SLOTS,
            path_filter=path_filter,
        )
        print(f"      Scheduled {len(scheduled)} clip(s).")
    except RuntimeError as exc:
        print(f"      Warning: scheduling skipped — {exc}")

    conn = get_global_connection(global_db)
    try:
        _set_status(conn, movie_id, "processed")
    finally:
        conn.close()

    print(f"Done: {title} ({movie_id})")
