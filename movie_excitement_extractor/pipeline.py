import os
import sys
import json
import time
import logging
import ctypes
import numpy as np
from typing import Dict, Any, List

import cv2

from .audio import extract_audio, compute_audio_deltas
from .scene import find_scenes
from .video import get_video_metadata, compute_light_deltas, extract_and_format_clip, extract_chunk_video, ensure_font, OVERLAY_TEXT
from .scoring import compute_fused_score, select_top_candidates
from . import tracking

def format_movie_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

def _set_low_priority() -> None:
    try:
        if sys.platform == "win32":
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(10)
    except Exception:
        pass


def analyze_signal_candidates(
    movie_path: str,
    output_dir: str,
    movie_basename: str,
    logger: logging.Logger,
    scene_threshold: float,
    start_sec: float,
    end_sec: float,
    w_audio: float,
    w_light: float,
    bonus_factor: float,
    sigma_threshold: float,
    scaler_type: str,
    fusion_method: str,
    chunk_duration_sec: float = 600.0,
    overlap_sec: float = 30.0,
    tracking_db_path: str = None,
    config_hash: str = None,
) -> Dict[str, Any]:
    """
    Runs the full signal analysis pipeline in serial 10-minute chunks to avoid
    saturating CPU and RAM on long movies. Each chunk is stream-copied (no re-encoding),
    analysed independently, then deleted. Raw deltas are aggregated across chunks and
    normalised globally so the final excitement scores are movie-wide, not per-chunk.
    Progress is persisted to SQLite so an interrupted run resumes from the last
    unfinished chunk rather than starting over.
    """
    cv2.setNumThreads(2)
    _set_low_priority()

    meta = get_video_metadata(movie_path)
    total_duration = meta["duration"]

    proc_start = start_sec if start_sec is not None else 0.0
    proc_end = end_sec if end_sec is not None else total_duration

    chunks = []
    i = 0
    pos = proc_start
    while pos < proc_end:
        c_start = pos
        c_end = min(pos + chunk_duration_sec + overlap_sec, proc_end)
        chunks.append({"index": i, "start_sec": c_start, "end_sec": c_end, "duration_sec": c_end - c_start})
        pos += chunk_duration_sec
        i += 1

    logger.info(f"Chunked processing: {len(chunks)} chunk(s) of ~{chunk_duration_sec / 60:.0f} min, {overlap_sec}s overlap")

    chunks_dir = os.path.join(output_dir, "chunks")
    os.makedirs(chunks_dir, exist_ok=True)

    all_candidates: List[float] = []
    all_audio_deltas: List[float] = []
    all_light_deltas: List[float] = []
    any_has_audio = False

    for chunk in chunks:
        cidx = chunk["index"]
        c_start = chunk["start_sec"]
        c_end = chunk["end_sec"]
        c_dur = chunk["duration_sec"]

        label = f"Chunk {cidx + 1}/{len(chunks)} [{format_movie_time(c_start)}-{format_movie_time(c_end)}]"

        if tracking_db_path and config_hash:
            row = tracking.get_chunk_row(tracking_db_path, movie_path, config_hash, cidx)
            if row and row["status"] == "done":
                logger.info(f"{label}: already done — loading from DB")
                all_candidates.extend(json.loads(row["candidates_json"]))
                all_audio_deltas.extend(json.loads(row["audio_deltas_json"]))
                all_light_deltas.extend(json.loads(row["light_deltas_json"]))
                continue
            tracking.upsert_chunk_pending(tracking_db_path, movie_path, config_hash, cidx, c_start, c_end)

        logger.info(f"{label}: processing ({c_dur / 60:.1f} min)")

        chunk_video = os.path.join(chunks_dir, f"chunk_{cidx:04d}.mp4")
        chunk_wav = os.path.join(chunks_dir, f"chunk_{cidx:04d}.wav")

        try:
            extract_chunk_video(movie_path, c_start, c_dur, chunk_video)

            has_audio = extract_audio(chunk_video, chunk_wav)
            any_has_audio = any_has_audio or has_audio

            local_candidates = find_scenes(chunk_video, threshold=scene_threshold)
            logger.info(f"  {len(local_candidates)} scene cut(s) detected")

            if local_candidates:
                chunk_meta = get_video_metadata(chunk_video)
                audio_deltas = compute_audio_deltas(chunk_wav, local_candidates, has_audio)
                light_deltas = compute_light_deltas(
                    chunk_video, local_candidates, chunk_meta["fps"], chunk_meta["frame_count"]
                )
                abs_candidates = [ts + c_start for ts in local_candidates]
            else:
                abs_candidates, audio_deltas, light_deltas = [], np.array([]), np.array([])

            all_candidates.extend(abs_candidates)
            all_audio_deltas.extend(audio_deltas.tolist() if len(audio_deltas) else [])
            all_light_deltas.extend(light_deltas.tolist() if len(light_deltas) else [])

            if tracking_db_path and config_hash:
                tracking.mark_chunk_done(
                    tracking_db_path, movie_path, config_hash, cidx,
                    abs_candidates,
                    audio_deltas.tolist() if len(audio_deltas) else [],
                    light_deltas.tolist() if len(light_deltas) else [],
                )
        finally:
            for path in (chunk_wav, chunk_video):
                if os.path.exists(path):
                    try:
                        os.remove(path)
                    except Exception:
                        pass

    try:
        if os.path.isdir(chunks_dir) and not os.listdir(chunks_dir):
            os.rmdir(chunks_dir)
    except Exception:
        pass

    logger.info(f"All chunks done. Total candidates across movie: {len(all_candidates)}")

    fused_scores: List[float] = []
    if all_candidates:
        audio_arr = np.array(all_audio_deltas, dtype=float)
        light_arr = np.array(all_light_deltas, dtype=float)

        logger.info(f"Global normalization across {len(all_candidates)} candidates (scaler: {scaler_type})")
        audio_scaled, light_scaled, co_bonus, fused_arr = compute_fused_score(
            audio_deltas=audio_arr,
            light_deltas=light_arr,
            scaler_type=scaler_type,
            w_audio=w_audio,
            w_light=w_light,
            bonus_factor=bonus_factor,
            sigma_threshold=sigma_threshold,
            fusion_method=fusion_method,
        )

        logger.debug("-" * 125)
        logger.debug(
            f"{'Time (HH:MM:SS)':<18} | {'Audio Delta':<12} | {'Light Delta':<12} | "
            f"{'Audio Scaled':<12} | {'Light Scaled':<12} | {'Bonus':<10} | {'Fused Score':<12}"
        )
        logger.debug("-" * 125)
        for i, ts in enumerate(all_candidates):
            logger.debug(
                f"{format_movie_time(ts):<18} | {all_audio_deltas[i]:<12.6f} | {all_light_deltas[i]:<12.6f} | "
                f"{audio_scaled[i]:<12.6f} | {light_scaled[i]:<12.6f} | {co_bonus[i]:<10.6f} | {fused_arr[i]:<12.6f}"
            )
        logger.debug("-" * 125)

        fused_scores = fused_arr.tolist()

    return {
        "meta": meta,
        "has_audio": any_has_audio,
        "candidates": all_candidates,
        "fused_scores": fused_scores,
    }

def extract_excitement_clips(
    movie_path: str,
    output_dir: str = None,
    n: int = 5,
    t: float = 90.0,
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
    tracking_db_path: str = tracking.DEFAULT_DB_PATH,
    chunk_duration_sec: float = 600.0,
) -> Dict[str, Any]:
    """
    Main orchestration: excitement clip extraction with chunked processing to
    prevent CPU/RAM saturation on long movies.
    """
    start_time_wall = time.time()

    movie_basename = os.path.splitext(os.path.basename(movie_path))[0]

    if not output_dir:
        output_dir = os.path.join("output", movie_basename)
    os.makedirs(output_dir, exist_ok=True)

    log_file = os.path.join(output_dir, f"{movie_basename}.log")

    logger = logging.getLogger(f"extractor_{movie_basename}_{time.time_ns()}")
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
    logger.info("Movie Excitement Extractor Run Configuration:")
    logger.info(f"  Input movie path: {movie_path}")
    logger.info(f"  Output directory: {output_dir}")
    logger.info(f"  n (clips requested): {n}")
    logger.info(f"  t (clip duration): {t} seconds")
    logger.info(f"  w_audio: {w_audio}")
    logger.info(f"  w_light: {w_light}")
    logger.info(f"  bonus_factor: {bonus_factor}")
    logger.info(f"  sigma_threshold: {sigma_threshold}")
    logger.info(f"  scaler_type: {scaler_type}")
    logger.info(f"  scene_threshold: {scene_threshold}")
    logger.info(f"  canvas_resolutions: {canvas_resolutions}")
    logger.info(f"  fusion_method: {fusion_method}")
    logger.info(f"  start_sec: {start_sec}")
    logger.info(f"  end_sec: {end_sec}")
    logger.info(f"  min_sigma: {min_sigma}")
    logger.info(f"  min_gap: {min_gap if min_gap is not None else f'{t} (defaults to clip duration)'}")
    logger.info(f"  chunk_duration_sec: {chunk_duration_sec}")
    logger.info("=" * 60)

    config_hash = tracking.compute_config_hash(
        n=n, t=t, w_audio=w_audio, w_light=w_light, bonus_factor=bonus_factor,
        sigma_threshold=sigma_threshold, scaler_type=scaler_type, scene_threshold=scene_threshold,
        fusion_method=fusion_method, start_sec=start_sec, end_sec=end_sec,
        min_sigma=min_sigma, min_gap=min_gap,
    )

    def _empty_result(summary_label: str) -> Dict[str, Any]:
        run_time = time.time() - start_time_wall
        logger.info("=" * 60)
        logger.info(f"Run Summary ({summary_label}):")
        logger.info(f"  Requested clips (n): {n}")
        logger.info(f"  Actual clips produced: 0")
        logger.info(f"  Total execution time: {run_time:.2f} seconds")
        logger.info("=" * 60)
        res = {
            "movie_path": movie_path,
            "output_dir": output_dir,
            "log_file": log_file,
            "requested_n": n,
            "actual_n": 0,
            "total_run_time": run_time,
            "output_files": [],
            "ffmpeg_commands": [],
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
            chunk_duration_sec=chunk_duration_sec,
            tracking_db_path=tracking_db_path,
            config_hash=config_hash,
        )
        meta = analysis["meta"]
        duration = meta["duration"]
        width = meta["width"]
        height = meta["height"]
        has_audio = analysis["has_audio"]
        candidates = analysis["candidates"]
        fused_scores = analysis["fused_scores"]

        if len(candidates) == 0:
            logger.warning("Shortfall event: No candidate timestamps generated. No exciting moments can be extracted.")
            return _empty_result("No Candidates")

        gap = min_gap if min_gap is not None else t
        selected_indices = select_top_candidates(
            candidates=candidates,
            fused_scores=fused_scores,
            n=n,
            min_sigma=min_sigma,
            min_gap=gap,
        )
        actual_n = len(selected_indices)

        if actual_n == 0:
            logger.warning(
                f"No candidates cleared the excitement quality bar (min_sigma={min_sigma}); "
                "this range has no clear standout moments, so no clips will be produced rather than padding with weak ones."
            )
            return _empty_result("No Standout Moments")
        elif actual_n < n:
            logger.info(
                f"Only {actual_n} candidate(s) cleared the quality bar and {gap:.1f}s minimum spacing "
                f"(requested up to {n}); producing fewer clips instead of padding with weaker moments."
            )

        logger.info(f"Selected top {actual_n} exciting moments:")
        for idx in selected_indices:
            ts = candidates[idx]
            logger.info(f"  Moment at {format_movie_time(ts)} (score: {fused_scores[idx]:.4f})")

        output_files = []
        ffmpeg_commands = []
        for rank, idx in enumerate(selected_indices):
            ts = candidates[idx]
            time_str = format_movie_time(ts)

            clip_dur = t
            if ts + t > duration:
                clip_dur = duration - ts
                logger.info(
                    f"Truncation event: Clip starting at {time_str} runs past movie end. "
                    f"Truncating duration from {t} to {clip_dur:.2f} seconds."
                )

            for (res_w, res_h) in canvas_resolutions:
                suffix = f"_{res_w}x{res_h}" if len(canvas_resolutions) > 1 else ""
                output_filename = f"{movie_basename}_clip_{rank + 1}{suffix}.mp4"
                output_path = os.path.join(output_dir, output_filename)

                logger.info(
                    f"Extracting clip {rank + 1}/{actual_n} ({res_w}x{res_h}) "
                    f"starting at {time_str} (duration: {clip_dur:.2f}s) to {output_path}"
                )

                try:
                    cmd_executed = extract_and_format_clip(
                        video_path=movie_path,
                        start_time=ts,
                        duration=clip_dur,
                        target_w=res_w,
                        target_h=res_h,
                        src_w=width,
                        src_h=height,
                        has_audio=has_audio,
                        output_path=output_path,
                        overlay_text=OVERLAY_TEXT,
                        overlay_font_path=ensure_font(),
                    )
                    ffmpeg_commands.append(cmd_executed)
                    output_files.append(output_path)
                    logger.info(f"Successfully extracted clip {rank + 1} ({res_w}x{res_h}) to {output_path}")
                    tracking.register_clip(
                        db_path=tracking_db_path,
                        movie_path=movie_path,
                        mode="single",
                        unit_index=rank + 1,
                        clip_path=output_path,
                        resolution=f"{res_w}x{res_h}",
                        source_timestamps=[ts],
                        duration_sec=clip_dur,
                        config_hash=config_hash,
                    )
                except Exception as e:
                    logger.error(f"Failed to extract clip starting at {time_str} ({res_w}x{res_h}): {e}")

        run_time = time.time() - start_time_wall
        logger.info("=" * 60)
        logger.info("Run Summary:")
        logger.info(f"  Requested clips (n): {n}")
        logger.info(f"  Actual clips produced: {actual_n}")
        logger.info(f"  Total execution time: {run_time:.2f} seconds")
        logger.info("  FFmpeg commands executed:")
        for cmd in ffmpeg_commands:
            logger.info(f"    {cmd}")
        logger.info("  Generated files:")
        for path in output_files:
            logger.info(f"    {path}")
        logger.info("=" * 60)

        res = {
            "movie_path": movie_path,
            "output_dir": output_dir,
            "log_file": log_file,
            "requested_n": n,
            "actual_n": actual_n,
            "total_run_time": run_time,
            "output_files": output_files,
            "ffmpeg_commands": ffmpeg_commands,
        }
        fh.close()
        logger.removeHandler(fh)
        logger.removeHandler(sh)
        return res

    except Exception as e:
        logger.error(f"Pipeline crashed with error: {e}")
        fh.close()
        logger.removeHandler(fh)
        logger.removeHandler(sh)
        raise e
