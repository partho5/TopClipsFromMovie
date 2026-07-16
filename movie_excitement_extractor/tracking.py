import os
import json
import sqlite3
import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

DEFAULT_DB_PATH = os.path.join("output", "tracking.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    movie_path TEXT NOT NULL,
    mode TEXT NOT NULL CHECK(mode IN ('single', 'montage')),
    unit_index INTEGER NOT NULL,
    clip_path TEXT NOT NULL UNIQUE,
    resolution TEXT NOT NULL,
    source_timestamps TEXT NOT NULL,
    duration_sec REAL NOT NULL,
    config_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS schedule (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id INTEGER NOT NULL UNIQUE REFERENCES clips(id),
    platform TEXT,
    scheduled_time TEXT,
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'scheduled', 'posted', 'failed')),
    external_post_id TEXT,
    last_error TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunk_progress (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    movie_path TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    chunk_start_sec REAL NOT NULL,
    chunk_end_sec REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'done')),
    candidates_json TEXT,
    audio_deltas_json TEXT,
    light_deltas_json TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT,
    UNIQUE(movie_path, config_hash, chunk_index)
);
"""

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """
    Opens (creating if needed) the tracking database and ensures the schema exists.
    Caller is responsible for closing the returned connection.
    """
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    conn.commit()
    return conn

def compute_config_hash(**params: Any) -> str:
    """
    Stable hash of the extraction parameters that produced a clip, so a future
    run can tell whether an existing output file was built with the same
    settings (e.g. weights, scaler, subclip duration) or is stale.
    """
    canonical = json.dumps(params, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

def register_clip(
    db_path: str,
    movie_path: str,
    mode: str,
    unit_index: int,
    clip_path: str,
    resolution: str,
    source_timestamps: List[float],
    duration_sec: float,
    config_hash: str,
) -> int:
    """
    Records a successfully produced clip/reel. Re-registering the same clip_path
    (e.g. on a resumed run) overwrites its metadata rather than duplicating a row.
    Also ensures a 'pending' schedule row exists for it, so it shows up for the
    social scheduler until something explicitly schedules it.
    """
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO clips (movie_path, mode, unit_index, clip_path, resolution,
                                source_timestamps, duration_sec, config_hash, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'completed', ?)
            ON CONFLICT(clip_path) DO UPDATE SET
                movie_path=excluded.movie_path,
                mode=excluded.mode,
                unit_index=excluded.unit_index,
                resolution=excluded.resolution,
                source_timestamps=excluded.source_timestamps,
                duration_sec=excluded.duration_sec,
                config_hash=excluded.config_hash,
                status='completed',
                created_at=excluded.created_at
            """,
            (
                movie_path, mode, unit_index, clip_path, resolution,
                json.dumps(source_timestamps), duration_sec, config_hash, _now_iso(),
            ),
        )
        conn.commit()
        clip_id = conn.execute("SELECT id FROM clips WHERE clip_path = ?", (clip_path,)).fetchone()["id"]
        conn.execute(
            """
            INSERT INTO schedule (clip_id, status, updated_at)
            VALUES (?, 'pending', ?)
            ON CONFLICT(clip_id) DO NOTHING
            """,
            (clip_id, _now_iso()),
        )
        conn.commit()
        return clip_id
    finally:
        conn.close()

def get_clip_by_path(db_path: str, clip_path: str) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM clips WHERE clip_path = ?", (clip_path,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()

def is_scheduled(db_path: str, clip_path: str) -> bool:
    """True if the clip has an active schedule row (scheduled or already posted)."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT s.status FROM schedule s
            JOIN clips c ON c.id = s.clip_id
            WHERE c.clip_path = ?
            """,
            (clip_path,),
        ).fetchone()
        return bool(row) and row["status"] in ("scheduled", "posted")
    finally:
        conn.close()

def list_unscheduled_clips(db_path: str, path_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    Clips that are completed but whose schedule status is still 'pending'.

    If `path_filter` is given, restricts results to clips whose clip_path or
    movie_path starts with it (e.g. "output/Ikka"), so a single movie's
    clips can be scheduled separately from the rest of the tracking DB.
    """
    conn = get_connection(db_path)
    try:
        query = """
            SELECT c.*, s.status AS schedule_status FROM clips c
            JOIN schedule s ON s.clip_id = c.id
            WHERE c.status = 'completed' AND s.status = 'pending'
        """
        params: tuple = ()
        if path_filter:
            query += " AND (c.clip_path LIKE ? OR c.movie_path LIKE ?)"
            like_pattern = f"{path_filter}%"
            params = (like_pattern, like_pattern)
        query += " ORDER BY c.created_at ASC"
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()

def get_last_scheduled_time(db_path: str, platform: str) -> Optional[str]:
    """
    Latest scheduled_time (ISO 8601 string) already assigned for this platform,
    across both 'scheduled' and 'posted' rows. Used to compute where the next
    clip should land in the posting cadence. None if nothing has been
    scheduled for this platform yet.
    """
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT scheduled_time FROM schedule
            WHERE platform = ? AND status IN ('scheduled', 'posted') AND scheduled_time IS NOT NULL
            ORDER BY scheduled_time DESC
            LIMIT 1
            """,
            (platform,),
        ).fetchone()
        return row["scheduled_time"] if row else None
    finally:
        conn.close()

def mark_scheduled(db_path: str, clip_id: int, platform: str, scheduled_time: str) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE schedule SET status='scheduled', platform=?, scheduled_time=?, updated_at=? WHERE clip_id=?",
            (platform, scheduled_time, _now_iso(), clip_id),
        )
        conn.commit()
    finally:
        conn.close()

def mark_posted(db_path: str, clip_id: int, external_post_id: str = None) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE schedule SET status='posted', external_post_id=?, updated_at=? WHERE clip_id=?",
            (external_post_id, _now_iso(), clip_id),
        )
        conn.commit()
    finally:
        conn.close()

def mark_failed(db_path: str, clip_id: int, error_msg: str) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE schedule SET status='failed', last_error=?, updated_at=? WHERE clip_id=?",
            (error_msg, _now_iso(), clip_id),
        )
        conn.commit()
    finally:
        conn.close()


def upsert_chunk_pending(
    db_path: str,
    movie_path: str,
    config_hash: str,
    chunk_index: int,
    chunk_start_sec: float,
    chunk_end_sec: float,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO chunk_progress
                (movie_path, config_hash, chunk_index, chunk_start_sec, chunk_end_sec, status, created_at)
            VALUES (?, ?, ?, ?, ?, 'pending', ?)
            ON CONFLICT(movie_path, config_hash, chunk_index) DO NOTHING
            """,
            (movie_path, config_hash, chunk_index, chunk_start_sec, chunk_end_sec, _now_iso()),
        )
        conn.commit()
    finally:
        conn.close()


def get_chunk_row(
    db_path: str,
    movie_path: str,
    config_hash: str,
    chunk_index: int,
) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM chunk_progress WHERE movie_path=? AND config_hash=? AND chunk_index=?",
            (movie_path, config_hash, chunk_index),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def mark_chunk_done(
    db_path: str,
    movie_path: str,
    config_hash: str,
    chunk_index: int,
    candidates: List[float],
    audio_deltas: List[float],
    light_deltas: List[float],
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            UPDATE chunk_progress
            SET status='done',
                candidates_json=?,
                audio_deltas_json=?,
                light_deltas_json=?,
                completed_at=?
            WHERE movie_path=? AND config_hash=? AND chunk_index=?
            """,
            (
                json.dumps(candidates),
                json.dumps(audio_deltas),
                json.dumps(light_deltas),
                _now_iso(),
                movie_path, config_hash, chunk_index,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_all_chunks(
    db_path: str,
    movie_path: str,
    config_hash: str,
) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM chunk_progress WHERE movie_path=? AND config_hash=? ORDER BY chunk_index ASC",
            (movie_path, config_hash),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
