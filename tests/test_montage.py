import os
from unittest.mock import patch
import numpy as np
import pytest

from movie_excitement_extractor.montage import extract_montage_clips


def test_montage_merges_subclips_in_chronological_order(tmp_path):
    # Timestamps are deliberately NOT in score order: the highest-scoring moment
    # (score 3.0) occurs latest in the movie (ts=100), the lowest-scoring
    # qualifying moment (score 1.0) occurs earliest (ts=10). Score decides which
    # moments qualify; playback order within the reel must still follow the
    # movie's own timeline (ascending ts), not the score ranking.
    candidates = [100.0, 10.0, 50.0]
    fused_scores = np.array([3.0, 1.0, 2.0])

    fake_analysis = {
        "meta": {"duration": 1000.0, "fps": 25.0, "width": 640, "height": 360, "frame_count": 25000},
        "wav_path": str(tmp_path / "nonexistent.wav"),
        "has_audio": False,
        "candidates": candidates,
        "fused_scores": fused_scores,
    }

    merge_calls = []

    def fake_extract_and_format_clip(video_path, start_time, duration, target_w, target_h, src_w, src_h, has_audio, output_path):
        with open(output_path, "wb") as f:
            f.write(b"fake")
        return "fake ffmpeg extract cmd"

    def fake_merge_clips_with_crossfade(clip_paths, clip_durations, transition_duration, has_audio, output_path, overlay_text=None, overlay_font_path=None):
        merge_calls.append(list(clip_paths))
        with open(output_path, "wb") as f:
            f.write(b"fake")
        return "fake ffmpeg merge cmd"

    with patch("movie_excitement_extractor.montage.analyze_signal_candidates", return_value=fake_analysis), \
         patch("movie_excitement_extractor.montage.extract_and_format_clip", side_effect=fake_extract_and_format_clip), \
         patch("movie_excitement_extractor.montage.merge_clips_with_crossfade", side_effect=fake_merge_clips_with_crossfade):
        res = extract_montage_clips(
            movie_path="fake_movie.mp4",
            output_dir=str(tmp_path / "out"),
            n=1,
            min_sigma=-100.0,
            min_gap=0.0,
            subclip_duration=15.0,
            clips_per_reel=3,
            transition_duration=1.0,
            tracking_db_path=str(tmp_path / "tracking.db"),
        )

    assert res["actual_n"] == 1
    assert len(merge_calls) == 1

    merged_paths = merge_calls[0]
    # Sub-clip cache filenames are keyed by formatted timestamp, so their sort
    # order in the merge call reveals the chronological order they were merged in.
    assert "00_00_10" in merged_paths[0]  # ts=10 merged first
    assert "00_00_50" in merged_paths[1]  # ts=50 merged second
    assert "00_01_40" in merged_paths[2]  # ts=100 merged last
