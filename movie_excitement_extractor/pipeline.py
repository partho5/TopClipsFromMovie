import os
import time
import logging
from typing import Dict, Any, List

from .audio import extract_audio, compute_audio_deltas
from .scene import find_scenes
from .video import get_video_metadata, compute_light_deltas, extract_and_format_clip
from .scoring import compute_fused_score, select_top_candidates
from . import tracking

def format_movie_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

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
) -> Dict[str, Any]:
    """
    Stages 1-4 shared by every extraction mode: metadata, audio extraction,
    candidate scene detection (with optional start/end range filtering),
    signal delta extraction, and fused excitement scoring.
    """
    meta = get_video_metadata(movie_path)

    wav_path = os.path.join(output_dir, f"{movie_basename}_temp.wav")
    has_audio = extract_audio(movie_path, wav_path)

    candidates = find_scenes(movie_path, threshold=scene_threshold)
    logger.info(f"PySceneDetect found {len(candidates)} candidate scene cuts.")

    if start_sec is not None or end_sec is not None:
        orig_len = len(candidates)
        if start_sec is not None:
            candidates = [c for c in candidates if c >= start_sec]
        if end_sec is not None:
            candidates = [c for c in candidates if c <= end_sec]
        logger.info(f"Filtered candidate cuts to {len(candidates)} cuts within start range {start_sec}s and end range {end_sec}s (originally {orig_len} cuts).")

    fused_scores = []
    if len(candidates) > 0:
        logger.info("Computing signal deltas for candidates...")
        audio_deltas = compute_audio_deltas(wav_path, candidates, has_audio)
        light_deltas = compute_light_deltas(movie_path, candidates, meta["fps"], meta["frame_count"])

        logger.info(f"Normalizing signal deltas and computing fused excitement scores (Scaler: {scaler_type})...")
        audio_scaled, light_scaled, co_occurrence_bonus, fused_scores = compute_fused_score(
            audio_deltas=audio_deltas,
            light_deltas=light_deltas,
            scaler_type=scaler_type,
            w_audio=w_audio,
            w_light=w_light,
            bonus_factor=bonus_factor,
            sigma_threshold=sigma_threshold,
            fusion_method=fusion_method
        )

        logger.debug("-" * 125)
        logger.debug(f"{'Time (HH:MM:SS)':<18} | {'Audio Delta':<12} | {'Light Delta':<12} | {'Audio Scaled':<12} | {'Light Scaled':<12} | {'Bonus':<10} | {'Fused Score':<12}")
        logger.debug("-" * 125)
        for i, ts in enumerate(candidates):
            time_str = format_movie_time(ts)
            logger.debug(f"{time_str:<18} | {audio_deltas[i]:<12.6f} | {light_deltas[i]:<12.6f} | {audio_scaled[i]:<12.6f} | {light_scaled[i]:<12.6f} | {co_occurrence_bonus[i]:<10.6f} | {fused_scores[i]:<12.6f}")
        logger.debug("-" * 125)

    return {
        "meta": meta,
        "wav_path": wav_path,
        "has_audio": has_audio,
        "candidates": candidates,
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
) -> Dict[str, Any]:
    """
    Main orchestration function running the 8 stages of the movie excitement clip extraction.
    """
    start_time_wall = time.time()
    
    movie_basename = os.path.splitext(os.path.basename(movie_path))[0]
    
    if not output_dir:
        output_dir = os.path.join("output", movie_basename)
    os.makedirs(output_dir, exist_ok=True)
    
    log_file = os.path.join(output_dir, f"{movie_basename}.log")
    
    # Configure custom logger for this run
    logger = logging.getLogger(f"extractor_{movie_basename}_{time.time_ns()}")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    
    # File Handler for detailed logging (INFO and DEBUG)
    fh = logging.FileHandler(log_file, mode='w')
    fh.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    
    # Stream Handler for stdout/stderr feedback (INFO only)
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
    logger.info("=" * 60)
    
    def _empty_result(summary_label: str) -> Dict[str, Any]:
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except Exception:
                pass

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
            "ffmpeg_commands": []
        }
        fh.close()
        logger.removeHandler(fh)
        logger.removeHandler(sh)
        return res

    try:
        # Stages 1-4: Metadata, audio extraction, candidate detection, signal scoring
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

        if len(candidates) == 0:
            logger.warning("Shortfall event: No candidate timestamps generated. No exciting moments can be extracted.")
            return _empty_result("No Candidates")

        # Stage 5: Selection
        gap = min_gap if min_gap is not None else t
        selected_indices = select_top_candidates(
            candidates=candidates,
            fused_scores=fused_scores,
            n=n,
            min_sigma=min_sigma,
            min_gap=gap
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
            time_str = format_movie_time(ts)
            logger.info(f"  Moment at {time_str} (score: {fused_scores[idx]:.4f})")
            
        config_hash = tracking.compute_config_hash(
            n=n, t=t, w_audio=w_audio, w_light=w_light, bonus_factor=bonus_factor,
            sigma_threshold=sigma_threshold, scaler_type=scaler_type, scene_threshold=scene_threshold,
            fusion_method=fusion_method, start_sec=start_sec, end_sec=end_sec,
            min_sigma=min_sigma, min_gap=min_gap,
        )

        # Stage 6 & 7: Clip extraction & Canvas formatting
        output_files = []
        ffmpeg_commands = []
        for rank, idx in enumerate(selected_indices):
            ts = candidates[idx]
            time_str = format_movie_time(ts)

            # Duration truncation logic
            clip_dur = t
            if ts + t > duration:
                clip_dur = duration - ts
                logger.info(f"Truncation event: Clip starting at {time_str} runs past movie end. Truncating duration from {t} to {clip_dur:.2f} seconds.")

            for (res_w, res_h) in canvas_resolutions:
                suffix = f"_{res_w}x{res_h}" if len(canvas_resolutions) > 1 else ""
                output_filename = f"{movie_basename}_clip_{rank+1}{suffix}.mp4"
                output_path = os.path.join(output_dir, output_filename)

                logger.info(f"Extracting clip {rank+1}/{actual_n} ({res_w}x{res_h}) starting at {time_str} (duration: {clip_dur:.2f}s) to {output_path}")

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
                        output_path=output_path
                    )
                    ffmpeg_commands.append(cmd_executed)
                    output_files.append(output_path)
                    logger.info(f"Successfully extracted clip {rank+1} ({res_w}x{res_h}) to {output_path}")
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
                
        # Cleanup audio Wav
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
                logger.info("Cleaned up temporary audio WAV file.")
            except Exception as e:
                logger.warning(f"Could not remove temporary WAV file {wav_path}: {e}")
                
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
            "ffmpeg_commands": ffmpeg_commands
        }
        fh.close()
        logger.removeHandler(fh)
        logger.removeHandler(sh)
        return res
        
    except Exception as e:
        logger.error(f"Pipeline crashed with error: {e}")
        # Make sure audio Wav is cleaned up in case of crash
        temp_wav = os.path.join(output_dir, f"{movie_basename}_temp.wav") if 'movie_basename' in locals() else None
        if temp_wav and os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except Exception:
                pass
        fh.close()
        logger.removeHandler(fh)
        logger.removeHandler(sh)
        raise e
