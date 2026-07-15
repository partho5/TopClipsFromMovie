import numpy as np
from typing import List, Tuple

class BaseScaler:
    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

class ZScoreScaler(BaseScaler):
    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        mean = np.mean(x)
        std = np.std(x)
        if std == 0:
            return np.zeros_like(x)
        return (x - mean) / std

class MinMaxScaler(BaseScaler):
    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        xmin = np.min(x)
        xmax = np.max(x)
        diff = xmax - xmin
        if diff == 0:
            return np.zeros_like(x)
        return (x - xmin) / diff

class RobustScaler(BaseScaler):
    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return x
        median = np.median(x)
        q75, q25 = np.percentile(x, [75, 25])
        iqr = q75 - q25
        if iqr == 0:
            return np.zeros_like(x)
        return (x - median) / iqr

def get_scaler(scaler_type: str) -> BaseScaler:
    scaler_type_lower = scaler_type.lower().strip()
    if scaler_type_lower in ("zscore", "z-score", "z_score"):
        return ZScoreScaler()
    elif scaler_type_lower in ("minmax", "min-max", "min_max"):
        return MinMaxScaler()
    elif scaler_type_lower in ("robust", "robust_scaler"):
        return RobustScaler()
    else:
        raise ValueError(f"Unknown scaler type: {scaler_type}")

def compute_fused_score(
    audio_deltas: np.ndarray,
    light_deltas: np.ndarray,
    scaler_type: str = "z-score",
    w_audio: float = 0.5,
    w_light: float = 0.5,
    bonus_factor: float = 0.5,
    sigma_threshold: float = 1.0,
    fusion_method: str = "max",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes fused excitement score per candidate using the specified scaler and fusion method.
    
    Returns:
        (audio_scaled, light_scaled, co_occurrence_bonus, fused_score)
    """
    if len(audio_deltas) == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty, empty

    scaler = get_scaler(scaler_type)
    audio_scaled = scaler.fit_transform(audio_deltas)
    light_scaled = scaler.fit_transform(light_deltas)
    
    co_occurrence_bonus = np.zeros_like(audio_scaled)
    
    fusion_method_lower = fusion_method.lower().strip()
    if fusion_method_lower in ("max", "either"):
        fused_score = np.maximum(w_audio * audio_scaled, w_light * light_scaled)
    elif fusion_method_lower in ("classic", "sum", "co_occurrence"):
        for i in range(len(audio_scaled)):
            if audio_scaled[i] > sigma_threshold and light_scaled[i] > sigma_threshold:
                co_occurrence_bonus[i] = bonus_factor * min(audio_scaled[i], light_scaled[i])
        fused_score = (w_audio * audio_scaled) + (w_light * light_scaled) + co_occurrence_bonus
    else:
        raise ValueError(f"Unknown fusion method: {fusion_method}")
        
    return audio_scaled, light_scaled, co_occurrence_bonus, fused_score

def select_top_candidates(
    candidates: np.ndarray,
    fused_scores: np.ndarray,
    n: int,
    min_sigma: float = 0.75,
    min_gap: float = None,
) -> List[int]:
    """
    Greedily selects up to `n` candidate indices ranked by fused_score, subject to:
      - a quality gate: fused_score >= mean(fused_scores) + min_sigma * std(fused_scores),
        i.e. the moment must be a genuine standout relative to the rest of the movie's own
        signal distribution, not merely top-ranked among mediocre candidates.
      - a minimum time gap between any two selected candidates' timestamps, so one spike
        doesn't consume multiple slots with near-duplicate/overlapping clips.

    Returns fewer than n indices (possibly zero) when not enough candidates clear the
    quality gate, rather than padding the result with lower-quality moments.
    """
    if len(fused_scores) == 0:
        return []

    fused_scores = np.asarray(fused_scores, dtype=float)
    quality_bar = float(np.mean(fused_scores)) + min_sigma * float(np.std(fused_scores))

    eligible = [i for i in range(len(fused_scores)) if fused_scores[i] >= quality_bar]
    eligible.sort(key=lambda i: fused_scores[i], reverse=True)

    selected: List[int] = []
    selected_times: List[float] = []
    for i in eligible:
        ts = candidates[i]
        if min_gap is not None and any(abs(ts - st) < min_gap for st in selected_times):
            continue
        selected.append(i)
        selected_times.append(ts)
        if len(selected) >= n:
            break

    return selected

