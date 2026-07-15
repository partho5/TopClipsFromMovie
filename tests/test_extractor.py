from unittest.mock import patch, MagicMock
import pytest
import numpy as np
from movie_excitement_extractor.scoring import (
    ZScoreScaler,
    MinMaxScaler,
    RobustScaler,
    compute_fused_score,
    get_scaler,
    select_top_candidates,
)
from movie_excitement_extractor.video import calculate_scale_and_pad, merge_clips_with_crossfade

def test_z_score_scaler():
    scaler = ZScoreScaler()
    # Standard array
    arr = np.array([1.0, 2.0, 3.0])
    scaled = scaler.fit_transform(arr)
    assert np.allclose(scaled, np.array([-1.22474487, 0.0, 1.22474487]))
    
    # Constant array (std = 0)
    arr_const = np.array([5.0, 5.0, 5.0])
    scaled_const = scaler.fit_transform(arr_const)
    assert np.allclose(scaled_const, np.array([0.0, 0.0, 0.0]))
    
    # Empty array
    assert len(scaler.fit_transform(np.array([]))) == 0

def test_min_max_scaler():
    scaler = MinMaxScaler()
    # Standard array
    arr = np.array([10.0, 20.0, 30.0])
    scaled = scaler.fit_transform(arr)
    assert np.allclose(scaled, np.array([0.0, 0.5, 1.0]))
    
    # Constant array
    arr_const = np.array([5.0, 5.0, 5.0])
    scaled_const = scaler.fit_transform(arr_const)
    assert np.allclose(scaled_const, np.array([0.0, 0.0, 0.0]))
    
    # Empty array
    assert len(scaler.fit_transform(np.array([]))) == 0

def test_robust_scaler():
    scaler = RobustScaler()
    # Standard array
    arr = np.array([10.0, 20.0, 30.0])
    scaled = scaler.fit_transform(arr)
    # Median is 20. Q25 is 15, Q75 is 25. IQR is 10.
    # (10-20)/10 = -1, (20-20)/10 = 0, (30-20)/10 = 1
    assert np.allclose(scaled, np.array([-1.0, 0.0, 1.0]))
    
    # Constant array (IQR = 0)
    arr_const = np.array([5.0, 5.0, 5.0])
    scaled_const = scaler.fit_transform(arr_const)
    assert np.allclose(scaled_const, np.array([0.0, 0.0, 0.0]))
    
    # Empty array
    assert len(scaler.fit_transform(np.array([]))) == 0

def test_get_scaler():
    assert isinstance(get_scaler("z-score"), ZScoreScaler)
    assert isinstance(get_scaler("min-max"), MinMaxScaler)
    assert isinstance(get_scaler("robust"), RobustScaler)
    
    with pytest.raises(ValueError):
        get_scaler("invalid-scaler")

def test_calculate_scale_and_pad():
    # Landscape 16:9 source (1920x1080) to Portrait 9:16 target (1080x1920)
    new_w, new_h, pad_x, pad_y = calculate_scale_and_pad(1920, 1080, 1080, 1920)
    assert new_w == 1080
    assert new_h == 606  # 1080 * 1080 / 1920 = 607.5, even is 606
    assert pad_x == 0
    assert pad_y == (1920 - 606) // 2
    assert new_w % 2 == 0
    assert new_h % 2 == 0
    
    # Portrait 9:16 source (1080x1920) to Portrait 9:16 target (1080x1920)
    new_w, new_h, pad_x, pad_y = calculate_scale_and_pad(1080, 1920, 1080, 1920)
    assert new_w == 1080
    assert new_h == 1920
    assert pad_x == 0
    assert pad_y == 0

def test_compute_fused_score():
    audio_deltas = np.array([1.0, 5.0, 10.0])
    light_deltas = np.array([2.0, 4.0, 12.0])
    
    # MinMaxScaler is deterministic and easy to calculate manually
    # audio_deltas scaled: [0, 4/9, 1] -> [0.0, 0.444444, 1.0]
    # light_deltas scaled: [0, 2/10, 1] -> [0.0, 0.2, 1.0]
    # Threshold = 0.3. Index 1: audio_scaled = 0.444 > 0.3, light_scaled = 0.2 (not > 0.3, no bonus)
    # Index 2: audio_scaled = 1.0 > 0.3, light_scaled = 1.0 > 0.3 (bonus = 0.5 * min(1, 1) = 0.5)
    # Index 0: fused = 0.5 * 0 + 0.5 * 0 + 0 = 0.0
    # Index 1: fused = 0.5 * 0.444444 + 0.5 * 0.2 + 0 = 0.322222
    # Index 2: fused = 0.5 * 1.0 + 0.5 * 1.0 + 0.5 = 1.5
    
    audio_scaled, light_scaled, bonus, fused = compute_fused_score(
        audio_deltas,
        light_deltas,
        scaler_type="min-max",
        w_audio=0.5,
        w_light=0.5,
        bonus_factor=0.5,
        sigma_threshold=0.3,
        fusion_method="classic"
    )
    
    assert np.allclose(audio_scaled, np.array([0.0, 4/9, 1.0]))
    assert np.allclose(light_scaled, np.array([0.0, 0.2, 1.0]))
    assert np.allclose(bonus, np.array([0.0, 0.0, 0.5]))
    assert np.allclose(fused, np.array([0.0, 0.32222222, 1.5]))

def test_compute_fused_score_max():
    audio_deltas = np.array([1.0, 5.0, 10.0])
    light_deltas = np.array([2.0, 4.0, 12.0])
    
    # MinMaxScaler scaled values:
    # audio_scaled: [0.0, 4/9, 1.0] -> weighted (w_audio=0.6): [0.0, 2.4/9 (0.2666), 0.6]
    # light_scaled: [0.0, 0.2, 1.0] -> weighted (w_light=0.4): [0.0, 0.08, 0.4]
    # Fused max: [max(0,0), max(0.2666,0.08), max(0.6,0.4)] = [0.0, 0.2666667, 0.6]
    
    audio_scaled, light_scaled, bonus, fused = compute_fused_score(
        audio_deltas,
        light_deltas,
        scaler_type="min-max",
        w_audio=0.6,
        w_light=0.4,
        fusion_method="max"
    )
    
    assert np.allclose(audio_scaled, np.array([0.0, 4/9, 1.0]))
    assert np.allclose(light_scaled, np.array([0.0, 0.2, 1.0]))
    assert np.allclose(bonus, np.array([0.0, 0.0, 0.0]))
    assert np.allclose(fused, np.array([0.0, 0.26666667, 0.6]))


def test_select_top_candidates_empty():
    assert select_top_candidates(np.array([]), np.array([]), n=5) == []


def test_select_top_candidates_quality_gate_rejects_mediocre_moments():
    # One real spike (score 10) among near-flat noise (score 0): only the spike
    # should clear a mean + 0.75*std quality bar, even though n=5 was requested.
    candidates = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    fused_scores = np.array([0.0, 0.0, 0.0, 0.0, 10.0])

    selected = select_top_candidates(candidates, fused_scores, n=5, min_sigma=0.75, min_gap=1.0)

    assert selected == [4]  # fewer than n, not padded with weak moments


def test_select_top_candidates_enforces_min_gap():
    # Two clusters of nearby candidates; only the top scorer in each cluster
    # should survive the minimum time gap, even though 3 slots (n=3) are available.
    candidates = np.array([0.0, 5.0, 10.0, 100.0, 105.0, 110.0])
    fused_scores = np.array([10.0, 9.0, 8.0, 1.0, 1.0, 1.0])

    selected = select_top_candidates(candidates, fused_scores, n=3, min_sigma=-100.0, min_gap=20.0)

    assert selected == [0, 3]  # index 1,2,4,5 all fall within min_gap of an already-picked moment


def test_select_top_candidates_caps_at_n():
    candidates = np.array([0.0, 50.0, 100.0, 150.0])
    fused_scores = np.array([1.0, 2.0, 3.0, 4.0])

    selected = select_top_candidates(candidates, fused_scores, n=2, min_sigma=-100.0, min_gap=1.0)

    assert selected == [3, 2]  # highest scores first, capped at n=2


def test_merge_clips_with_crossfade_offset_chain():
    # Verifies the cumulative xfade/acrossfade offset math for a 3-clip chain
    # without invoking real ffmpeg: offset_j = sum(durations[0:j]) - j*transition_duration.
    with patch("movie_excitement_extractor.video.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0)
        cmd = merge_clips_with_crossfade(
            clip_paths=["a.mp4", "b.mp4", "c.mp4"],
            clip_durations=[15.0, 15.0, 15.0],
            transition_duration=1.0,
            has_audio=True,
            output_path="out.mp4",
        )

    mock_run.assert_called_once()
    assert "xfade=transition=fade:duration=1.000000:offset=14.000000[v1]" in cmd
    assert "xfade=transition=fade:duration=1.000000:offset=28.000000[vout]" in cmd
    assert "acrossfade=d=1.000000[a1]" in cmd
    assert "acrossfade=d=1.000000[aout]" in cmd
    assert cmd.count("-i ") == 3
    assert "-map [vout]" in cmd and "-map [aout]" in cmd


def test_merge_clips_with_crossfade_no_audio():
    with patch("movie_excitement_extractor.video.subprocess.run") as mock_run:
        mock_run.return_value = MagicMock(returncode=0)
        cmd = merge_clips_with_crossfade(
            clip_paths=["a.mp4", "b.mp4"],
            clip_durations=[10.0, 10.0],
            transition_duration=2.0,
            has_audio=False,
            output_path="out.mp4",
        )

    assert "acrossfade" not in cmd
    assert "-an" in cmd


def test_merge_clips_with_crossfade_requires_at_least_two_clips():
    with pytest.raises(ValueError):
        merge_clips_with_crossfade(
            clip_paths=["a.mp4"],
            clip_durations=[10.0],
            transition_duration=1.0,
            has_audio=True,
            output_path="out.mp4",
        )

