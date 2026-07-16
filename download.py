#!/usr/bin/env python3
"""
Automated pipeline: picks the next unprocessed movie from fmftp, downloads it,
extracts excitement clips, and schedules them to Facebook.

Run with no arguments for fully automated mode:
    python download.py

Or target a specific movie ID:
    python download.py 21027

Other commands:
    python download.py --list-queue
"""
import argparse
import sys

from movie_excitement_extractor import tracking
from movie_excitement_extractor.downloader import (
    DEFAULT_LIBRARY,
    DEFAULT_SORT,
    DOWNLOAD_DIR,
    GLOBAL_DB_PATH,
    get_global_connection,
    pick_next_movie_id,
    run_pipeline,
)


def _list_queue(db_path: str) -> None:
    conn = get_global_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, year, status, updated_at FROM movies ORDER BY queued_at DESC"
        ).fetchall()
    finally:
        conn.close()

    if not rows:
        print("Global queue is empty.")
        return

    print(f"{'ID':>8}  {'Status':<12}  {'Year':>4}  Title")
    print("-" * 64)
    for r in rows:
        print(f"{r['id']:>8}  {r['status']:<12}  {r['year'] or '':>4}  {r['title']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and process the next fmftp movie through TopClips."
    )
    parser.add_argument(
        "movie_id", nargs="?", type=int,
        help="Specific fmftp movie ID to process. Omit to auto-pick the next unprocessed movie.",
    )
    parser.add_argument(
        "--list-queue", action="store_true",
        help="Print all movies in the global DB and exit.",
    )
    parser.add_argument(
        "--global-db", type=str, default=GLOBAL_DB_PATH,
        help=f"Global queue DB path (default: {GLOBAL_DB_PATH}).",
    )
    parser.add_argument(
        "--download-dir", type=str, default=DOWNLOAD_DIR,
        help=f"Directory for downloaded movie files (default: {DOWNLOAD_DIR}).",
    )
    parser.add_argument(
        "--tracking-db", type=str, default=tracking.DEFAULT_DB_PATH,
        help=f"Per-clip tracking DB path (default: {tracking.DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--library", type=int, default=DEFAULT_LIBRARY,
        help=f"fmftp library ID to draw from in auto mode (default: {DEFAULT_LIBRARY}).",
    )
    parser.add_argument(
        "--sort", type=str, default=DEFAULT_SORT,
        help=f"Sort order for auto-picking (default: {DEFAULT_SORT}).",
    )
    parser.add_argument("-n", type=int, default=5, help="Max clips to extract (default: 5).")
    parser.add_argument("-t", type=float, default=90.0, help="Clip duration in seconds (default: 90).")

    args = parser.parse_args()

    if args.list_queue:
        _list_queue(args.global_db)
        sys.exit(0)

    movie_id = args.movie_id
    if movie_id is None:
        print("Auto-picking next unprocessed movie from fmftp catalogue...")
        movie_id = pick_next_movie_id(
            db_path=args.global_db,
            library=args.library,
            sort=args.sort,
        )
        if movie_id is None:
            print("No unprocessed movies found in the catalogue.")
            sys.exit(0)
        print(f"Selected movie ID: {movie_id}")

    run_pipeline(
        movie_id=movie_id,
        global_db=args.global_db,
        download_dir=args.download_dir,
        tracking_db=args.tracking_db,
        n=args.n,
        t=args.t,
    )


if __name__ == "__main__":
    main()
