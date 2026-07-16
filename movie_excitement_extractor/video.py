import os
import cv2
import numpy as np
import subprocess
import logging
import requests
from typing import List, Optional, Tuple, Dict, Any

logger = logging.getLogger("movie_excitement_extractor")

OVERLAY_TEXT = "Full Movie Link"

# Bundled at <repo_root>/assets/fonts/DejaVuSans-Bold.ttf so the overlay
# renders identically regardless of which OS this runs on (no dependency on
# whatever fonts happen to be installed system-wide). If this file is ever
# gitignored for exceeding the repo's 1MB bundling threshold, it is
# downloaded on demand the next time it's needed.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FONT_PATH = os.path.join(_REPO_ROOT, "assets", "fonts", "DejaVuSans-Bold.ttf")
FONT_DOWNLOAD_URL = "https://raw.githubusercontent.com/dejavu-fonts/dejavu-fonts/master/ttf/DejaVuSans-Bold.ttf"


def ensure_font(font_path: str = DEFAULT_FONT_PATH, font_url: str = FONT_DOWNLOAD_URL) -> str:
    """
    Ensures the overlay font exists on disk, downloading it if missing, and
    returns its path.
    """
    if os.path.exists(font_path):
        return font_path

    logger.info(f"Overlay font not found at {font_path}; downloading from {font_url}")
    os.makedirs(os.path.dirname(font_path), exist_ok=True)
    resp = requests.get(font_url, timeout=30)
    resp.raise_for_status()
    with open(font_path, "wb") as f:
        f.write(resp.content)
    return font_path

def get_video_metadata(video_path: str) -> Dict[str, Any]:
    """
    Reads basic video metadata using OpenCV.
    Returns a dict with: duration, fps, width, height, frame_count.
    """
    logger.info(f"Retrieving video metadata for {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if fps <= 0:
        fps = 25.0  # fallback
        logger.warning(f"Could not read FPS, falling back to {fps}")
        
    duration = frame_count / fps
    cap.release()
    
    metadata = {
        "duration": duration,
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": frame_count
    }
    logger.info(f"Metadata: {metadata}")
    return metadata

def compute_light_deltas(
    video_path: str,
    timestamps: list[float],
    fps: float,
    frame_count: int,
    num_samples: int = 5,
    sample_step_frames: int = 1
) -> np.ndarray:
    """
    Computes light deltas for candidate timestamps by sampling HSV V channel values.
    """
    if len(timestamps) == 0:
        return np.array([], dtype=float)
        
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Failed to open video {video_path} for frame sampling.")
        return np.zeros(len(timestamps), dtype=float)
        
    deltas = []
    for ts in timestamps:
        center_frame = int(ts * fps)
        
        # Calculate indices before and after
        before_indices = [
            center_frame - i * sample_step_frames 
            for i in range(num_samples, 0, -1)
        ]
        after_indices = [
            center_frame + i * sample_step_frames 
            for i in range(num_samples)
        ]
        
        before_v = []
        for idx in before_indices:
            idx = max(0, min(frame_count - 1, idx))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                if len(frame.shape) == 2:  # grayscale
                    mean_v = np.mean(frame)
                else:
                    try:
                        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                        mean_v = np.mean(hsv[:, :, 2])
                    except Exception:
                        mean_v = np.mean(frame)
                before_v.append(mean_v)
                
        after_v = []
        for idx in after_indices:
            idx = max(0, min(frame_count - 1, idx))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                if len(frame.shape) == 2:  # grayscale
                    mean_v = np.mean(frame)
                else:
                    try:
                        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                        mean_v = np.mean(hsv[:, :, 2])
                    except Exception:
                        mean_v = np.mean(frame)
                after_v.append(mean_v)
                
        avg_before = np.mean(before_v) if len(before_v) > 0 else 0.0
        avg_after = np.mean(after_v) if len(after_v) > 0 else 0.0
        deltas.append(abs(avg_after - avg_before))
        
    cap.release()
    return np.array(deltas, dtype=float)

def calculate_scale_and_pad(
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int
) -> Tuple[int, int, int, int]:
    """
    Calculates scale and padding to fit src image inside target canvas preserving aspect ratio.
    Ensures width and height are even integers.
    Returns: (new_w, new_h, pad_x, pad_y)
    """
    scale = min(target_w / src_w, target_h / src_h)
    new_w = int(src_w * scale)
    new_h = int(src_h * scale)
    
    # Ensure divisible by 2 for codec compatibility
    new_w = (new_w // 2) * 2
    new_h = (new_h // 2) * 2
    
    # Recalculate padding to keep centered
    pad_x = (target_w - new_w) // 2
    pad_y = (target_h - new_h) // 2
    
    return new_w, new_h, pad_x, pad_y

def extract_and_format_clip(
    video_path: str,
    start_time: float,
    duration: float,
    target_w: int,
    target_h: int,
    src_w: int,
    src_h: int,
    has_audio: bool,
    output_path: str,
    overlay_text: Optional[str] = None,
    overlay_font_path: Optional[str] = None,
) -> str:
    """
    Extracts clip starting at start_time for duration and reformats onto target_w x target_h canvas.
    If overlay_text is given, burns a yellow banner with black text at the top center.
    Returns the exact ffmpeg command executed.
    """
    new_w, new_h, pad_x, pad_y = calculate_scale_and_pad(src_w, src_h, target_w, target_h)

    vf_filter = f"scale={new_w}:{new_h},pad={target_w}:{target_h}:{pad_x}:{pad_y}:black"

    if overlay_text:
        font_path = overlay_font_path or ensure_font()
        escaped_text = overlay_text.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
        escaped_font = font_path.replace("\\", "/").replace(":", "\\:")
        vf_filter += (
            f",drawtext=fontfile='{escaped_font}':text='{escaped_text}':"
            "fontcolor=black:fontsize=48:box=1:boxcolor=yellow:boxborderw=14:"
            "x=(w-text_w)/2:y=20"
        )

    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_time:.6f}",
        "-i", video_path,
        "-t", f"{duration:.6f}",
        "-vf", vf_filter,
        "-c:v", "libx264",
    ]
    
    if has_audio:
        cmd += ["-c:a", "aac"]
    else:
        cmd += ["-an"]
        
    cmd.append(output_path)
    
    cmd_str = " ".join(cmd)
    logger.info(f"Executing extraction: {cmd_str}")
    
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return cmd_str

def extract_chunk_video(
    movie_path: str,
    start_sec: float,
    duration_sec: float,
    output_path: str,
) -> None:
    """Cuts a segment from movie_path using ffmpeg stream copy (no re-encoding)."""
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start_sec:.3f}",
        "-i", movie_path,
        "-t", f"{duration_sec:.3f}",
        "-c", "copy",
        "-avoid_negative_ts", "make_zero",
        output_path,
    ]
    logger.info(f"Extracting chunk [{start_sec:.1f}s, {start_sec + duration_sec:.1f}s) → {output_path}")
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)


def merge_clips_with_crossfade(
    clip_paths: List[str],
    clip_durations: List[float],
    transition_duration: float,
    has_audio: bool,
    output_path: str,
    overlay_text: Optional[str] = None,
    overlay_font_path: Optional[str] = None,
) -> str:
    """
    Merges 2+ pre-extracted clips (same resolution/codec, e.g. all produced by
    extract_and_format_clip) into a single output, joined by ffmpeg xfade (video)
    and acrossfade (audio) crossfade transitions.

    clip_durations must be the actual duration of each corresponding clip in
    clip_paths, used to compute cumulative xfade offsets.

    If `overlay_text` is given, the merged output gets a banner burned in on
    top of the final xfade result: a yellow rectangle with black text,
    top-aligned with 10px padding from the top edge, horizontally centered.
    `overlay_font_path` defaults to the bundled DejaVu Sans Bold font
    (downloaded on demand via ensure_font() if missing).

    Returns the exact ffmpeg command executed.
    """
    if len(clip_paths) < 2:
        raise ValueError("merge_clips_with_crossfade requires at least 2 clips.")

    cmd = ["ffmpeg", "-y"]
    for p in clip_paths:
        cmd += ["-i", p]

    filter_parts = []
    prev_v = "0:v"
    prev_a = "0:a"
    cumulative = clip_durations[0]
    k = len(clip_paths)
    for j in range(1, k):
        offset = cumulative - transition_duration * j
        out_v = f"v{j}" if j < k - 1 else "vout"
        out_a = f"a{j}" if j < k - 1 else "aout"
        filter_parts.append(
            f"[{prev_v}][{j}:v]xfade=transition=fade:duration={transition_duration:.6f}:offset={offset:.6f}[{out_v}]"
        )
        if has_audio:
            filter_parts.append(f"[{prev_a}][{j}:a]acrossfade=d={transition_duration:.6f}[{out_a}]")
        prev_v = out_v
        prev_a = out_a
        cumulative += clip_durations[j]

    final_v = prev_v
    if overlay_text:
        font_path = overlay_font_path or ensure_font()
        escaped_text = overlay_text.replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
        escaped_font_path = font_path.replace("\\", "/").replace(":", "\\:")
        filter_parts.append(
            f"[{prev_v}]drawtext=fontfile='{escaped_font_path}':text='{escaped_text}':"
            "fontcolor=black:fontsize=48:box=1:boxcolor=yellow:boxborderw=14:"
            "x=(w-text_w)/2:y=20[vfinal]"
        )
        final_v = "vfinal"

    filter_complex = ";".join(filter_parts)

    cmd += ["-filter_complex", filter_complex, "-map", f"[{final_v}]"]
    if has_audio:
        cmd += ["-map", f"[{prev_a}]", "-c:a", "aac"]
    else:
        cmd += ["-an"]
    cmd += ["-c:v", "libx264", output_path]

    cmd_str = " ".join(cmd)
    logger.info(f"Executing crossfade merge: {cmd_str}")

    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return cmd_str
