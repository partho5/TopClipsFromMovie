# Movie Excitement Clip Extractor — Technical Plan

## 1. Objective

Given a single local movie file, automatically find the n=5 most exciting moments and cut them into reel-ready clips of default duration t=90 seconds. Excitement is defined as timestamps where sudden sound intensity change and sudden lighting change happen together. Every decision, score, and action gets written to a project-named log file.

## 2. Pipeline Stages

𝗦𝘁𝗮𝗴𝗲 𝟭 — Preprocessing
Extract the audio track from the movie file into a separate wav using ffmpeg. Read basic metadata (duration, fps, resolution) using OpenCV or ffprobe.

𝗦𝘁𝗮𝗴𝗲 𝟮 — Candidate timestamp generation
Run PySceneDetect (ContentDetector or AdaptiveDetector, threshold configurable) over the full movie to get a list of scene cut timestamps. These cuts become the candidate pool of "interesting moments" instead of scanning every frame, which keeps the pipeline fast on a full length movie.

𝗦𝘁𝗮𝗴𝗲 𝟯 — Signal extraction per candidate
For each candidate timestamp:
- Audio intensity delta: compute short-term RMS energy (via librosa) in a small window just before and just after the timestamp, take the absolute difference.
- Lighting delta: sample a few frames just before and after the timestamp, compute mean luminance (HSV V channel average via OpenCV), take the absolute difference.

𝗦𝘁𝗮𝗴𝗲 𝟰 — Scoring and fusion
Normalize audio deltas and lighting deltas across all candidates using z-scores. Combine into one fused excitement score per candidate (method proposed in section 3).

𝗦𝘁𝗮𝗴𝗲 𝟱 — Selection
Rank all candidates by fused score, descending. Take the top n (default 5). If fewer than n candidates exist in the movie, return however many are available. No overlap restriction between selected clips, ranking is purely by score.

𝗦𝘁𝗮𝗴𝗲 𝟲 — Clip extraction
For each selected timestamp, extract a clip starting at that timestamp and running forward t seconds (default 90). If the movie ends before t seconds have passed, the clip is truncated to whatever remains, never forced to full length. Extraction done via ffmpeg with accurate seeking (re-encode, not stream copy, since cut points rarely land on keyframes).

𝗦𝘁𝗮𝗴𝗲 𝟳 — Reel formatting
Each extracted clip is placed onto a 9:16 black canvas (1080×1920 default, configurable). The clip is scaled to fit without cropping or reframing, and centered on the canvas with black bars filling the remaining space. No content is cut to force a vertical frame.

𝗦𝘁𝗮𝗴𝗲 𝟴 — Logging
Every decision across all stages is written to a single project log file, described in section 6.

## 3. Scoring Method (proposed)

Since simultaneity of audio and lighting change is the core signal, a plain average is not enough, it needs to reward true co-occurrence.

For each candidate timestamp t:

```
audio_z(t)  = z-score of audio_delta(t) across all candidates
light_z(t)  = z-score of light_delta(t) across all candidates

co_occurrence_bonus(t) = bonus_factor × min(audio_z(t), light_z(t))
                          if audio_z(t) > σ_threshold AND light_z(t) > σ_threshold
                          else 0

fused_score(t) = (w_audio × audio_z(t)) + (w_light × light_z(t)) + co_occurrence_bonus(t)
```

Proposed defaults: w_audio = 0.5, w_light = 0.5, bonus_factor = 0.5, σ_threshold = 1.0 (one standard deviation above the mean). This means a candidate with only a loud sound spike or only a lighting flash still scores, but a candidate where both spike together gets pushed noticeably higher, which matches the stated definition of "most exciting."

All five weights/thresholds above are configurable variables, not hardcoded.

## 4. Clip Selection Logic

- Peak timestamp sits at the very start of the clip, clip runs peak → peak + t.
- Overlap between the five output clips is allowed, since selection is by score alone.
- If a peak is within t seconds of the movie's end, the clip is shortened accordingly rather than skipped or padded.
- If fewer than n qualifying candidates exist, output fewer than n, this is never forced.

## 5. Output Formatting

- Canvas: 9:16, default 1080×1920, configurable.
- Original clip scaled to fit inside the canvas preserving its native aspect ratio, no cropping, no reframing, no zoom.
- Clip centered horizontally and vertically, remaining space filled with black bars (pillarbox/letterbox as needed depending on the clip's own aspect ratio).
- Output codec/container: mp4/h264 by default, configurable.

## 6. Logging Spec

- One log file per run, named automatically after the movie file, e.g. `<movie_basename>.log`.
- Stored inside an output project folder named after the movie, e.g. `output/<movie_basename>/`.
- Uses Python's standard logging module, one FileHandler, INFO level for decisions and DEBUG level for raw per-candidate scores.
- Every log line is timestamped with wall-clock time. Any line referring to a movie moment also includes the in-movie timestamp (HH:MM:SS).

Log must capture, at minimum:
1. Run configuration used (movie path, n, t, weights, thresholds, canvas size, scene detector settings).
2. Number of candidate cut points found by PySceneDetect.
3. Full candidate table: timestamp, audio_delta, light_delta, audio_z, light_z, co-occurrence bonus, fused_score.
4. The ranking decision and which candidates were selected as the top n.
5. Any truncation events (clip shortened because it hit the end of the movie).
6. Any shortfall event (fewer than n candidates available, and why).
7. Exact ffmpeg command used for each extraction and each reel formatting step.
8. Final output file paths.
9. A run summary at the end (requested n, actual n produced, total run time).

## 7. Configuration Parameters

| Parameter | Default | Description |
|---|---|---|
| n | 5 | Number of exciting clips to produce |
| t | 90 | Clip duration in seconds |
| w_audio | 0.5 | Weight of audio signal in fused score |
| w_light | 0.5 | Weight of lighting signal in fused score |
| bonus_factor | 0.5 | Weight of co-occurrence bonus |
| σ_threshold | 1.0 | Z-score threshold to trigger co-occurrence bonus |
| scene_detector | ContentDetector | PySceneDetect algorithm |
| scene_threshold | library default | Sensitivity of scene cut detection |
| canvas_width × height | 1080×1920 | Output reel canvas size |
| output_dir | `output/<movie_basename>/` | Where clips and log are written |

## 8. Edge Cases to Handle

- Movie has no audio track, or a silent stretch, audio_delta is 0 rather than crashing.
- Movie is shorter than t seconds total.
- Very few scene cuts detected (e.g. long unbroken shots), fewer than n candidates, log the shortfall and proceed with what is available.
- Variable frame rate source files, timestamp math must use actual presentation time, not frame count × assumed fps.
- Long runtime movies (2+ hours), avoid full-frame-by-frame scanning for lighting, only sample frames near candidate timestamps.
- Candidate timestamps clustered very close together, allowed to both appear in the top n since overlap is permitted.

## 9. Library Stack

- `scenedetect` (PySceneDetect) — candidate timestamp generation
- `librosa` — audio RMS/energy analysis
- `opencv-python` — frame sampling and luminance analysis
- `numpy` — scoring math, z-scores
- `ffmpeg` (via subprocess or `ffmpeg-python`) — audio extraction, clip cutting, reel canvas formatting
- `logging` (standard library) — structured project log
- `argparse` — CLI configuration surface for all parameters in section 7

---

# Agent Prompt (for Antigravity)

Copy everything below into the agent.

```
Build a Python 3 CLI tool called movie_excitement_extractor that finds the most exciting moments in a single local movie file and exports them as vertical reel clips, following this exact pipeline:

CONTEXT
The tool takes one movie file path as input at runtime. It identifies n=5 (configurable) of the most exciting moments and exports each as a 9:16 reel clip of t=90 seconds (configurable), starting at the peak moment and running forward. If the peak is near the end of the movie, truncate the clip instead of padding or skipping it. If fewer than n qualifying moments exist, output fewer, never force the count.

PIPELINE
1. Extract the audio track from the movie with ffmpeg into a wav file.
2. Run PySceneDetect (ContentDetector, configurable threshold) across the full movie to get a list of scene cut timestamps. These are the candidate excitement points.
3. For each candidate timestamp, compute:
   - audio_delta: absolute difference in short-term RMS energy (via librosa) between a small window just before and just after the timestamp.
   - light_delta: absolute difference in mean HSV-V luminance between a few sampled frames just before and just after the timestamp (via OpenCV).
4. Z-score normalize audio_delta and light_delta across all candidates to get audio_z and light_z.
5. Compute a fused excitement score per candidate:
   fused_score = (w_audio * audio_z) + (w_light * light_z) + co_occurrence_bonus
   where co_occurrence_bonus = bonus_factor * min(audio_z, light_z) only when both audio_z and light_z exceed sigma_threshold standard deviations above the mean, otherwise 0.
   Defaults: w_audio=0.5, w_light=0.5, bonus_factor=0.5, sigma_threshold=1.0. All four must be CLI-configurable.
6. Rank candidates by fused_score descending, select the top n. No overlap restriction between selected clips.
7. For each selected candidate, extract a clip from its timestamp forward t seconds using ffmpeg with accurate re-encoded seeking, truncated if it would run past the end of the movie.
8. Reformat each clip onto a 9:16 canvas (default 1080x1920, configurable) with the original clip scaled to fit without cropping or reframing, centered, with black bars filling the rest, using ffmpeg's scale+pad filters.
9. Write every decision to a single log file named after the movie file (e.g. moviebasename.log), placed in output/<moviebasename>/. Use Python's logging module with a FileHandler. Log the run config, full candidate score table, selection reasoning, any truncation or shortfall events, every ffmpeg command executed, all output file paths, and a final run summary. Every log line has a wall-clock timestamp, and every line referencing a movie moment includes the in-movie HH:MM:SS timestamp.

CONFIGURATION (all via argparse, all defaults as stated above)
n, t, w_audio, w_light, bonus_factor, sigma_threshold, scene_detector threshold, output canvas width/height, output directory.

REQUIREMENTS
- Handle movies with no audio track or silent stretches gracefully, audio_delta becomes 0, no crash.
- Handle movies shorter than t seconds.
- Handle fewer scene cuts than n, log the shortfall, proceed with what's available.
- Use actual presentation timestamps, not frame-count times assumed fps, to stay correct on variable frame rate sources.
- For long movies, only sample frames near candidate timestamps for lighting analysis, do not scan every frame.
- Output project folder and log file name are both derived automatically from the input movie's filename.

LIBRARIES
scenedetect, librosa, opencv-python, numpy, ffmpeg via subprocess, logging, argparse.

Deliver a working CLI script plus a short README explaining the parameters and how to run it.
```
