import os
import json
import shutil
import time
import logging
from typing import Dict, Any, List

from .pipeline import analyze_signal_candidates, format_movie_time
from .video import extract_and_format_clip, merge_clips_with_crossfade, ensure_font, OVERLAY_TEXT
from .scoring import select_top_candidates
from . import tracking

def extract_montage_clips(
    movie_path: str,
    output_dir: str = None,
    n: int = 5,
    w_audio: float = 0.5,
    w_light: float = 0.5,
    bonus_factor: float = 0.5,
    sigma_threshold: float = 1.0,
    scaler_type: str = "z-score",
    scene_threshold: float = 27.0,
    canvas_width: int = 1080,
    canvas_height: int = 1920,
    canvas_resolutions: List[tuple] = None,
    fusion_method: str = "max",
    start_sec: float = None,
    end_sec: float = None,
    min_sigma: float = 0.75,
    min_gap: float = None,
    subclip_duration: float = 15.0,
    clips_per_reel: int = 5,
    transition_duration: float = 1.0,
    tracking_db_path: str = tracking.DEFAULT_DB_PATH,
) -> Dict[str, Any]:
    """
    Builds up to n "reel" videos, each a crossfade montage of clips_per_reel short
    (subclip_duration) exciting sub-clips. n*clips_per_reel candidates are scored and
    selected using the same quality-gated select_top_candidates() logic as the
    single-clip pipeline, then chunked into groups of clips_per_reel in score-rank
    order (reel 1 = strongest group). A leftover remainder smaller than clips_per_reel
    is dropped rather than shipped as an incomplete reel.

    Score only decides which moments make a reel; within a reel, clips are then
    re-sorted and merged in chronological (movie timeline) order, not score order,
    so playback follows the story instead of jumping around by excitement rank.

    Sub-clips and reels are cached under output_dir/.montage_cache using deterministic
    filenames; a reel already present on disk is skipped entirely, and a sub-clip
    already extracted is reused. This makes an interrupted run resumable by simply
    re-running the same command. The cache is deleted only once every requested reel
    (across every requested resolution) has been produced successfully.
    """
    if clips_per_reel < 2:
        raise ValueError(f"clips_per_reel must be >= 2 for a crossfade montage, got {clips_per_reel}.")
    if transition_duration >= subclip_duration:
        raise ValueError(
            f"transition_duration ({transition_duration}s) must be shorter than "
            f"subclip_duration ({subclip_duration}s)."
        )

    start_time_wall = time.time()

    movie_basename = os.path.splitext(os.path.basename(movie_path))[0]

    if not output_dir:
        output_dir = os.path.join("output", movie_basename)
    os.makedirs(output_dir, exist_ok=True)

    cache_dir = os.path.join(output_dir, ".montage_cache")
    os.makedirs(cache_dir, exist_ok=True)

    log_file = os.path.join(output_dir, f"{movie_basename}_montage.log")

    logger = logging.getLogger(f"montage_{movie_basename}_{time.time_ns()}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    if not canvas_resolutions:
        canvas_resolutions = [(canvas_width, canvas_height)]

    logger.info("=" * 60)
    logger.info("Movie Excitement Montage Run Configuration:")
    logger.info(f"  Input movie path: {movie_path}")
    logger.info(f"  Output directory: {output_dir}")
    logger.info(f"  n (reels requested): {n}")
    logger.info(f"  clips_per_reel: {clips_per_reel}")
    logger.info(f"  subclip_duration: {subclip_duration} seconds")
    logger.info(f"  transition_duration: {transition_duration} seconds")
    logger.info(f"  canvas_resolutions: {canvas_resolutions}")
    logger.info(f"  min_sigma: {min_sigma}")
    logger.info(f"  min_gap: {min_gap if min_gap is not None else f'{subclip_duration} (defaults to subclip duration)'}")
    logger.info("=" * 60)

    def _finish(actual_n: int, output_files: List[str], cache_intact: bool) -> Dict[str, Any]:
        if not cache_intact and os.path.isdir(cache_dir):
            try:
                shutil.rmtree(cache_dir)
                logger.info("All reels completed successfully; cleaned up montage cache.")
            except Exception as e:
                logger.warning(f"Could not remove montage cache directory {cache_dir}: {e}")

        run_time = time.time() - start_time_wall
        logger.info("=" * 60)
        logger.info("Run Summary:")
        logger.info(f"  Requested reels (n): {n}")
        logger.info(f"  Actual reels produced: {actual_n}")
        logger.info(f"  Total execution time: {run_time:.2f} seconds")
        logger.info("=" * 60)

        res = {
            "movie_path": movie_path,
            "output_dir": output_dir,
            "log_file": log_file,
            "requested_n": n,
            "actual_n": actual_n,
            "total_run_time": run_time,
            "output_files": output_files,
        }
        fh.close()
        logger.removeHandler(fh)
        logger.removeHandler(sh)
        return res

    try:
        analysis = analyze_signal_candidates(
            movie_path=movie_path,
            output_dir=output_dir,
            movie_basename=movie_basename,
            logger=logger,
            scene_threshold=scene_threshold,
            start_sec=start_sec,
            end_sec=end_sec,
            w_audio=w_audio,
            w_light=w_light,
            bonus_factor=bonus_factor,
            sigma_threshold=sigma_threshold,
            scaler_type=scaler_type,
            fusion_method=fusion_method,
        )
        meta = analysis["meta"]
        duration = meta["duration"]
        width = meta["width"]
        height = meta["height"]
        wav_path = analysis["wav_path"]
        has_audio = analysis["has_audio"]
        candidates = analysis["candidates"]
        fused_scores = analysis["fused_scores"]

        # The temp audio WAV is only needed for signal analysis above; safe to
        # remove now regardless of how the rest of the montage build goes.
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except Exception:
                pass

        if len(candidates) == 0:
            logger.warning("Shortfall event: No candidate timestamps generated. No reels can be built.")
            return _finish(0, [], cache_intact=True)

        gap = min_gap if min_gap is not None else subclip_duration
        needed = n * clips_per_reel
        selected_indices = select_top_candidates(
            candidates=candidates,
            fused_scores=fused_scores,
            n=needed,
            min_sigma=min_sigma,
            min_gap=gap
        )

        actual_reels = len(selected_indices) // clips_per_reel
        leftover = len(selected_indices) - actual_reels * clips_per_reel
        if leftover > 0:
            logger.info(f"Dropping {leftover} leftover standout moment(s): not enough to form a full {clips_per_reel}-clip reel.")

        if actual_reels == 0:
            logger.warning(
                f"Only {len(selected_indices)} candidate(s) cleared the excitement quality bar "
                f"(min_sigma={min_sigma}), not enough to form a single {clips_per_reel}-clip reel. "
                "No reels will be produced rather than padding with weak moments."
            )
            return _finish(0, [], cache_intact=True)
        elif actual_reels < n:
            logger.info(
                f"Only enough standout moments for {actual_reels} reel(s) (requested up to {n}); "
                "producing fewer reels instead of padding with weaker moments."
            )

        config_hash = tracking.compute_config_hash(
            n=n, w_audio=w_audio, w_light=w_light, bonus_factor=bonus_factor,
            sigma_threshold=sigma_threshold, scaler_type=scaler_type, scene_threshold=scene_threshold,
            fusion_method=fusion_method, start_sec=start_sec, end_sec=end_sec,
            min_sigma=min_sigma, min_gap=min_gap, subclip_duration=subclip_duration,
            clips_per_reel=clips_per_reel, transition_duration=transition_duration,
        )

        output_files = []
        completed_reel_indices = set()
        any_failure = False

        for res_w, res_h in canvas_resolutions:
            res_suffix = f"_{res_w}x{res_h}" if len(canvas_resolutions) > 1 else ""

            for reel_idx in range(actual_reels):
                # Which moments belong to this reel is decided by score-rank (reel 1 = the
                # strongest group of moments overall). But within a reel, clips must play back
                # in the order they occur in the movie, not in score order, so sort chronologically.
                group = sorted(
                    selected_indices[reel_idx * clips_per_reel:(reel_idx + 1) * clips_per_reel],
                    key=lambda idx: candidates[idx]
                )
                reel_timestamps = [candidates[i] for i in group]
                reel_filename = f"{movie_basename}_reel_{reel_idx + 1}{res_suffix}.mp4"
                reel_path = os.path.join(output_dir, reel_filename)

                # The filename alone no longer encodes which moments/config produced it
                # (reel_1.mp4 stays reel_1.mp4 across runs), so before trusting an existing
                # file as "already done", confirm the tracking DB shows it was built from
                # the *same* selected moments and config as this run. Otherwise it's stale
                # (e.g. produced under a different --min-sigma) and must be rebuilt.
                existing = tracking.get_clip_by_path(tracking_db_path, reel_path)
                is_resumable = (
                    os.path.exists(reel_path)
                    and existing is not None
                    and existing["config_hash"] == config_hash
                    and json.loads(existing["source_timestamps"]) == reel_timestamps
                )

                if os.path.exists(reel_path) and not is_resumable:
                    logger.info(f"Reel {reel_idx + 1} ({res_w}x{res_h}) exists but was built from a different selection/config; rebuilding.")

                if is_resumable:
                    logger.info(f"Reel {reel_idx + 1} ({res_w}x{res_h}) already exists at {reel_path}; skipping (resumed from cache).")
                    output_files.append(reel_path)
                    completed_reel_indices.add(reel_idx)
                    continue

                try:
                    subclip_paths = []
                    subclip_durs = []
                    for sub_idx in group:
                        ts = candidates[sub_idx]
                        sub_dur = subclip_duration
                        if ts + sub_dur > duration:
                            sub_dur = duration - ts

                        sub_time_str = format_movie_time(ts).replace(":", "_").replace(".", "_")
                        cache_filename = f"sub_{sub_time_str}_{int(round(subclip_duration))}s{res_suffix}.mp4"
                        cache_path = os.path.join(cache_dir, cache_filename)

                        if not os.path.exists(cache_path):
                            logger.info(f"Extracting sub-clip at {format_movie_time(ts)} ({res_w}x{res_h}, {sub_dur:.2f}s) to {cache_path}")
                            extract_and_format_clip(
                                video_path=movie_path,
                                start_time=ts,
                                duration=sub_dur,
                                target_w=res_w,
                                target_h=res_h,
                                src_w=width,
                                src_h=height,
                                has_audio=has_audio,
                                output_path=cache_path
                            )
                        else:
                            logger.info(f"Reusing cached sub-clip {cache_path} (resumed from cache).")

                        subclip_paths.append(cache_path)
                        subclip_durs.append(sub_dur)

                    logger.info(f"Merging {len(subclip_paths)} sub-clips into reel {reel_idx + 1} ({res_w}x{res_h}) at {reel_path}")
                    merge_clips_with_crossfade(
                        clip_paths=subclip_paths,
                        clip_durations=subclip_durs,
                        transition_duration=transition_duration,
                        has_audio=has_audio,
                        output_path=reel_path,
                        overlay_text=OVERLAY_TEXT,
                        overlay_font_path=ensure_font(),
                    )
                    output_files.append(reel_path)
                    completed_reel_indices.add(reel_idx)
                    logger.info(f"Successfully built reel {reel_idx + 1} ({res_w}x{res_h}) at {reel_path}")
                    tracking.register_clip(
                        db_path=tracking_db_path,
                        movie_path=movie_path,
                        mode="montage",
                        unit_index=reel_idx + 1,
                        clip_path=reel_path,
                        resolution=f"{res_w}x{res_h}",
                        source_timestamps=reel_timestamps,
                        duration_sec=sum(subclip_durs) - transition_duration * (len(subclip_durs) - 1),
                        config_hash=config_hash,
                    )
                except Exception as e:
                    any_failure = True
                    logger.error(f"Failed to build reel {reel_idx + 1} ({res_w}x{res_h}): {e}")

        cache_intact = any_failure or len(completed_reel_indices) < actual_reels
        return _finish(len(completed_reel_indices), output_files, cache_intact=cache_intact)

    except Exception as e:
        logger.error(f"Montage pipeline crashed with error: {e}")
        fh.close()
        logger.removeHandler(fh)
        logger.removeHandler(sh)
        raise e
