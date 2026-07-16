import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from movie_excitement_extractor import extract_excitement_clips, extract_montage_clips, tracking, schedule_pending_clips, facebook_client
from movie_excitement_extractor.social_scheduler import DEFAULT_DAYS_OF_WEEK, TIME_SLOTS

def parse_resolutions(res_str: str) -> list:
    if not res_str:
        return [(1080, 1920)]
    res_list = []
    for item in res_str.split(','):
        item = item.strip().lower()
        if not item:
            continue
        try:
            w_str, h_str = item.split('x')
            res_list.append((int(w_str), int(h_str)))
        except ValueError:
            raise argparse.ArgumentTypeError(f"Invalid resolution format: {item}. Must be WxH (e.g. 1080x1920)")
    return res_list

def parse_time_str(time_str: str) -> float:
    if not time_str:
        return None
    time_str = time_str.strip()
    try:
        parts = time_str.split(':')
        if len(parts) == 3:
            h = int(parts[0])
            m = int(parts[1])
            s = float(parts[2])
            return h * 3600 + m * 60 + s
        elif len(parts) == 2:
            m = int(parts[0])
            s = float(parts[1])
            return m * 60 + s
        elif len(parts) == 1:
            return float(parts[0])
        else:
            raise ValueError
    except Exception:
        raise argparse.ArgumentTypeError(
            f"Invalid time format: '{time_str}'. Must be H:MM:SS, M:SS, or seconds (float/int)."
        )

def run_scheduler(args) -> None:
    print(f"Checking tracking DB ({args.tracking_db}) for clips pending scheduling"
          + (f" under '{args.schedule_path}'" if args.schedule_path else "") + "...")
    days_of_week = [d.strip() for d in args.schedule_days.split(",") if d.strip()]
    time_slots = [t.strip() for t in args.schedule_times.split(",") if t.strip()]
    try:
        scheduled = schedule_pending_clips(
            db_path=args.tracking_db,
            platform=args.platform,
            days_of_week=days_of_week,
            time_slots=time_slots,
            path_filter=args.schedule_path,
        )
        print(f"Scheduled {len(scheduled)} clip(s) to {args.platform}.")
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Movie Excitement Clip Extractor — Finds and extracts vertical exciting clips from movie files."
    )
    # Target movies input
    parser.add_argument(
        "movies", nargs="*", type=str,
        help="One or more paths to local movie files to process."
    )
    parser.add_argument(
        "--dir", type=str, default=None,
        help="Path to a directory containing movie files to process."
    )
    
    # Configuration options
    parser.add_argument("-n", type=int, default=5, help="Number of exciting clips to produce per movie.")
    parser.add_argument("-t", type=float, default=90.0, help="Clip duration in seconds.")
    parser.add_argument("--w-audio", type=float, default=0.5, help="Weight of audio signal in fused score.")
    parser.add_argument("--w-light", type=float, default=0.5, help="Weight of lighting signal in fused score.")
    parser.add_argument("--bonus-factor", type=float, default=0.5, help="Weight of co-occurrence bonus.")
    parser.add_argument("--sigma-threshold", type=float, default=1.0, help="Z-score threshold to trigger co-occurrence bonus.")
    parser.add_argument(
        "--scaler", type=str, default="z-score", choices=["z-score", "min-max", "robust"],
        help="Feature scaling method for exciting metrics."
    )
    parser.add_argument("--scene-threshold", type=float, default=27.0, help="PySceneDetect ContentDetector sensitivity threshold.")
    parser.add_argument(
        "--resolutions", type=parse_resolutions, default="1080x1920",
        help="Comma-separated target clip canvas sizes (e.g., '1080x1920,720x1280')."
    )
    parser.add_argument(
        "--concurrency", type=int, default=2,
        help="Number of movies to process concurrently in batch scaling mode."
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Base output directory. If omitted, uses 'output/<movie_basename>/' for each movie."
    )
    parser.add_argument(
        "--fusion-method", type=str, default="max", choices=["max", "classic"],
        help="Method to fuse scaled audio/video metrics ('max' for either decides moment, 'classic' for co-occurrence summation)."
    )
    parser.add_argument(
        "--start", type=parse_time_str, default=None,
        help="Start range to restrict clip candidates to (format H:MM:SS, M:SS, or float seconds)."
    )
    parser.add_argument(
        "--end", type=parse_time_str, default=None,
        help="End range to restrict clip candidates to (format H:MM:SS, M:SS, or float seconds)."
    )
    parser.add_argument(
        "--min-sigma", type=float, default=0.75,
        help="Minimum standard deviations above the mean fused score a moment must reach to count as "
             "'exciting' (n is a cap, not a target; fewer than n clips are produced if not enough moments "
             "clear this bar rather than padding with weak ones). Lower = more permissive."
    )
    parser.add_argument(
        "--min-gap", type=float, default=None,
        help="Minimum seconds between two selected clip start times, to avoid near-duplicate/overlapping "
             "clips from the same spike. Defaults to the clip duration (-t) in normal mode, or to "
             "--montage-subclip-duration in --montage mode."
    )

    # Montage mode
    parser.add_argument(
        "--montage", action="store_true",
        help="Instead of n standalone clips, build n reels, each a crossfade montage of "
             "--montage-clips-per-reel short highlight sub-clips. In this mode, -n means "
             "'number of reels' (a cap, same quality-gated selection as normal mode applies "
             "to the underlying sub-clips)."
    )
    parser.add_argument(
        "--montage-subclip-duration", type=float, default=15.0,
        help="Duration in seconds of each highlight sub-clip within a reel (--montage mode only)."
    )
    parser.add_argument(
        "--montage-clips-per-reel", type=int, default=5,
        help="Number of sub-clips merged into each reel (--montage mode only)."
    )
    parser.add_argument(
        "--montage-transition-duration", type=float, default=1.0,
        help="Crossfade transition duration in seconds between sub-clips within a reel (--montage mode only)."
    )

    # Tracking / scheduling
    parser.add_argument(
        "--tracking-db", type=str, default=tracking.DEFAULT_DB_PATH,
        help=f"Path to the SQLite tracking database that every produced clip is registered into "
             f"(default: {tracking.DEFAULT_DB_PATH})."
    )
    parser.add_argument(
        "--schedule", action="store_true",
        help="After processing, schedule clips registered in the tracking DB that aren't scheduled "
             "yet as native scheduled Facebook Page posts, following the cadence set by "
             "--schedule-days and --schedule-times."
    )
    parser.add_argument(
        "--platform", type=str, default="facebook", choices=["facebook"],
        help="Social platform to schedule clips to (only 'facebook' is implemented so far)."
    )
    parser.add_argument(
        "--schedule-days", type=str, default=",".join(DEFAULT_DAYS_OF_WEEK),
        help=f"Comma-separated weekdays eligible for posting (e.g. 'Mon,Wed,Fri'). Default: {','.join(DEFAULT_DAYS_OF_WEEK)}"
    )
    parser.add_argument(
        "--schedule-times", type=str, default=",".join(TIME_SLOTS),
        help=f"Comma-separated time slots (HH:MM, UTC) to fill in order on each eligible day. Default: {','.join(TIME_SLOTS)}"
    )
    parser.add_argument(
        "--facebook-setup", action="store_true",
        help="Run the one-time interactive wizard that turns a short-lived Facebook token into a "
             "long-lived Page Access Token and saves it to .env. Run this once before using --schedule."
    )
    parser.add_argument(
        "--schedule-path", type=str, default=None,
        help="Restrict --schedule to clips whose clip_path or movie_path starts with this value "
             "(e.g. 'output/Ikka'), so one movie's clips can be scheduled separately from the rest "
             "of the tracking DB. Omit to schedule every pending clip in the DB."
    )
    parser.add_argument(
        "--schedule-only", action="store_true",
        help="Run only the social scheduler against the tracking DB and exit -- skips extraction "
             "entirely. No movie paths or --dir are required in this mode. Combine with "
             "--schedule-path to target one movie's output folder (e.g. output/Ikka) after the "
             "fact, without re-running extraction."
    )

    args = parser.parse_args()

    if args.facebook_setup:
        facebook_client.run_setup_wizard()
        sys.exit(0)

    if args.schedule_only:
        run_scheduler(args)
        sys.exit(0)

    if args.start is not None and args.end is not None and args.start >= args.end:
        print(f"Error: --start ({args.start}s) must be before --end ({args.end}s).", file=sys.stderr)
        sys.exit(1)

    # Collect files to process
    movie_files = []
    if args.movies:
        for path in args.movies:
            if os.path.exists(path):
                movie_files.append(path)
            else:
                print(f"Error: Movie path does not exist: {path}", file=sys.stderr)
                
    if args.dir:
        if os.path.isdir(args.dir):
            video_extensions = ('.mp4', '.mkv', '.avi', '.mov', '.webm', '.flv', '.m4v')
            for filename in os.listdir(args.dir):
                if filename.lower().endswith(video_extensions):
                    movie_files.append(os.path.join(args.dir, filename))
        else:
            print(f"Error: Directory path does not exist or is not a directory: {args.dir}", file=sys.stderr)

    # De-duplicate movie list
    movie_files = list(dict.fromkeys(movie_files))

    if not movie_files:
        print("Error: No movie files specified to process. Pass file paths or use --dir.", file=sys.stderr)
        parser.print_help()
        sys.exit(1)

    print(f"Found {len(movie_files)} movie file(s) to process.")

    common_kwargs = dict(
        n=args.n,
        w_audio=args.w_audio,
        w_light=args.w_light,
        bonus_factor=args.bonus_factor,
        sigma_threshold=args.sigma_threshold,
        scaler_type=args.scaler,
        scene_threshold=args.scene_threshold,
        canvas_resolutions=args.resolutions,
        fusion_method=args.fusion_method,
        start_sec=args.start,
        end_sec=args.end,
        min_sigma=args.min_sigma,
        min_gap=args.min_gap,
        tracking_db_path=args.tracking_db,
    )
    if args.montage:
        extract_fn = extract_montage_clips
        mode_kwargs = dict(
            subclip_duration=args.montage_subclip_duration,
            clips_per_reel=args.montage_clips_per_reel,
            transition_duration=args.montage_transition_duration,
        )
        unit_label = "reels"
    else:
        extract_fn = extract_excitement_clips
        mode_kwargs = dict(t=args.t)
        unit_label = "clips"

    # Process movies
    if len(movie_files) == 1:
        # Process sequentially if only 1 movie to simplify logs/output
        movie = movie_files[0]
        try:
            print(f"Processing movie: {movie}")
            extract_fn(
                movie_path=movie,
                output_dir=args.output_dir,
                **common_kwargs,
                **mode_kwargs,
            )
            print(f"Successfully processed {movie}")
        except Exception as e:
            print(f"Failed to process {movie}: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        # Process concurrently (concurrency scaling)
        print(f"Processing {len(movie_files)} movies concurrently with max concurrency of {args.concurrency}...")

        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {}
            for movie in movie_files:
                movie_basename = os.path.splitext(os.path.basename(movie))[0]
                movie_out_dir = None
                if args.output_dir:
                    movie_out_dir = os.path.join(args.output_dir, movie_basename)

                future = executor.submit(
                    extract_fn,
                    movie_path=movie,
                    output_dir=movie_out_dir,
                    **common_kwargs,
                    **mode_kwargs,
                )
                futures[future] = movie

            for future in as_completed(futures):
                movie = futures[future]
                try:
                    res = future.result()
                    print(f"Successfully processed movie: {movie}. Log saved to {res['log_file']}. Generated {res['actual_n']} {unit_label}.")
                except Exception as e:
                    print(f"Error processing movie {movie}: {e}", file=sys.stderr)

    if args.schedule:
        run_scheduler(args)

if __name__ == "__main__":
    main()
