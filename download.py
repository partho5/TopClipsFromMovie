#!/usr/bin/env python3
"""
Download a movie from fmftp by ID and run the full TopClips pipeline:
  fetch metadata -> download .mp4 -> extract clips -> schedule to Facebook

Usage:
    python download.py <movie_id>
    python download.py 21027 -n 3 -t 60
    python download.py --list-queue
"""
import argparse
import sys

from movie_excitement_extractor import tracking
from movie_excitement_extractor.downloader import (
    DOWNLOAD_DIR,
    GLOBAL_DB_PATH,
    get_global_connection,
    run_pipeline,
)


def _list_queue(db_path: str) -> None:
    conn = get_global_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT id, title, year, status, local_path, updated_at FROM movies ORDER BY queued_at DESC"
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
        description="Download and process an fmftp movie through TopClips."
    )
    parser.add_argument(
        "movie_id", nargs="?", type=int,
        help="fmftp movie ID to download and process.",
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
    parser.add_argument("-n", type=int, default=5, help="Max clips to extract (default: 5).")
    parser.add_argument("-t", type=float, default=90.0, help="Clip duration in seconds (default: 90).")

    args = parser.parse_args()

    if args.list_queue:
        _list_queue(args.global_db)
        sys.exit(0)

    if not args.movie_id:
        parser.print_help()
        sys.exit(1)

    run_pipeline(
        movie_id=args.movie_id,
        global_db=args.global_db,
        download_dir=args.download_dir,
        tracking_db=args.tracking_db,
        n=args.n,
        t=args.t,
    )


if __name__ == "__main__":
    main()
