import subprocess
import os
import numpy as np
import librosa
import logging
from typing import List

logger = logging.getLogger("movie_excitement_extractor")

def extract_audio(movie_path: str, wav_path: str) -> bool:
    """
    Extracts audio track from movie_path to wav_path using ffmpeg.
    Returns True if successful, False otherwise (e.g. no audio track).
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", movie_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "22050",
        "-ac", "1",
        wav_path
    ]
    logger.info(f"Running ffmpeg command to extract audio: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return True
    except subprocess.CalledProcessError as e:
        logger.warning(f"Failed to extract audio track from {movie_path}. The file might not have an audio track. Error: {e.stderr}")
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except Exception:
                pass
        return False

def compute_audio_deltas(
    wav_path: str,
    timestamps: List[float],
    has_audio: bool,
    window_duration: float = 2.0
) -> np.ndarray:
    """
    Computes absolute difference in short-term RMS energy before/after each timestamp.
    If has_audio is False, returns all zeros.
    """
    if not has_audio or not os.path.exists(wav_path) or len(timestamps) == 0:
        return np.zeros(len(timestamps), dtype=float)
        
    try:
        y, sr = librosa.load(wav_path, sr=None)
    except Exception as e:
        logger.error(f"Error loading extracted audio file {wav_path}: {e}. Returning zero audio deltas.")
        return np.zeros(len(timestamps), dtype=float)
        
    deltas = []
    window_samples = int(window_duration * sr)
    for ts in timestamps:
        idx = int(ts * sr)
        
        # Before window
        start_before = max(0, idx - window_samples)
        end_before = idx
        before_slice = y[start_before:end_before]
        
        # After window
        start_after = idx
        end_after = min(len(y), idx + window_samples)
        after_slice = y[start_after:end_after]
        
        rms_before = np.sqrt(np.mean(before_slice**2)) if len(before_slice) > 0 else 0.0
        rms_after = np.sqrt(np.mean(after_slice**2)) if len(after_slice) > 0 else 0.0
        
        delta = abs(rms_after - rms_before)
        deltas.append(delta)
        
    return np.array(deltas, dtype=float)
