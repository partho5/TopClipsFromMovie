# Movie Excitement Clip Extractor (TopClips)

A Python 3 CLI tool and module that automatically finds the most exciting moments in local movie files and exports them as vertical (9:16) reel-ready clips.

---

## What It Does

The tool processes local movie files through an 8-stage pipeline to select and format exciting highlights:
1. **Audio Preprocessing**: Extracts the audio track to a temporary WAV file using `ffmpeg`.
2. **Candidate Generation**: Runs `PySceneDetect` (using the `ContentDetector` algorithm) to find candidate scene cut timestamps.
3. **Signal Extraction**: 
   - **Audio Intensity Delta**: Computes short-term RMS energy (via `librosa`) in a window before and after each scene cut, measuring the volume change.
   - **Lighting Delta**: Samples frames before and after the cut, calculating the mean luminance (HSV V channel average via `OpenCV`) to measure the visual shift.
4. **Scoring & Normalization**: Standardizes audio and lighting metrics across all candidates using **Z-Score**, **Min-Max**, or **Robust Scaling** to make the metrics directly comparable.
5. **Fusion**: Computes a fused excitement score per candidate using:
   - **`max` (Default)**: Excitement is triggered by *either* a strong sound spike or a strong visual transition: `fused_score = max(w_audio * audio_scaled, w_light * light_scaled)`.
   - **`classic`**: Excitement is triggered by co-occurrence: `fused_score = w_audio * audio_z + w_light * light_z + bonus` (where co-occurrence bonus rewards simultaneous sound and lighting changes).
6. **Selection**: `n` is a *cap*, not a target. A candidate only qualifies if its fused score clears a quality bar (`mean + min_sigma * std` of that movie's own fused-score distribution) — a genuine statistical standout, not just whatever ranked highest among mediocre cuts. Among qualifying candidates, the top-scoring ones are greedily selected up to `n`, skipping any candidate within `min_gap` seconds of an already-selected moment (avoids picking several near-duplicate/overlapping cuts from the same spike). If fewer than `n` moments clear the bar, fewer clips are produced — no padding with weak filler.
7. **Clip Extraction**: Cuts a clip starting at each selected timestamp running forward for $t$ seconds, seeking accurately and re-encoding using `ffmpeg` subprocesses (truncating clips if they reach the end of the movie).
8. **Vertical Canvas Formatting**: Scales and centers the original clip onto a portrait (9:16) black canvas without cropping or reframing, letterboxing/pillarboxing dynamically using `ffmpeg` filter graphs.

---

## Installation

### Prerequisites
* **Python 3.10+**
* **ffmpeg** system binary (must be available in your system's `PATH`).

### Setup
1. Clone or navigate to the project folder:
   ```bash
   cd TopClips
   ```
2. Set up and activate the virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Use

### 1. Extracting Highlights from a Single Movie
Run the extraction on a single file with default settings (takes top 5 moments, cuts 90-second clips, and outputs to `output/<movie_basename>/`):
```bash
python main.py path/to/movie.mp4
```

### 2. Extracting Clips at Multiple Resolutions
You can scale output clips to multiple resolutions simultaneously. Filenames will automatically include the resolution suffixes (e.g. `_1080x1920.mp4`, `_720x1280.mp4`):
```bash
python main.py path/to/movie.mp4 --resolutions 1080x1920,720x1280
```

### 3. Restricting Processing to a Time Range
If you only want to search for exciting moments within part of the movie (e.g. skip the opening credits, or only scan the second act), pass `--start` and/or `--end` in `H:MM:SS`, `M:SS`, or plain seconds format:
```bash
python main.py path/to/movie.mp4 --start 0:10:00 --end 1:30:00
```
This restricts candidate scene cuts (and therefore extracted clips) to the `[start, end]` range. Omitting `--start` scans from the beginning; omitting `--end` scans to the end of the movie.

### 4. Processing a Directory Concurrently (Batch Scaling)
Scan a directory for video files and process them concurrently using multiple threads:
```bash
python main.py --dir path/to/movie_directory --concurrency 4
```

---

## Customization Parameters

All parameters can be tuned directly via the CLI:

### Core CLI Configuration Options

| Argument | Default | Description |
|---|---|---|
| `-n` | `5` | **Maximum** number of exciting moments to extract. Fewer clips are produced if not enough moments clear the quality bar — see `--min-sigma`. |
| `-t` | `90.0` | Clip duration in seconds. |
| `--min-sigma` | `0.75` | Minimum standard deviations above the mean fused score a moment must reach to count as "exciting". Lower = more permissive (more clips, weaker bar); higher = stricter (fewer, stronger clips). |
| `--min-gap` | *Clip duration (`-t`)* | Minimum seconds between two selected clips' start times, so one spike can't consume multiple slots with near-duplicate/overlapping clips. |
| `--scaler` | `z-score` | Scaling method for excitement metrics. Choices: `z-score`, `min-max`, `robust` (useful for handling extreme spikes/outliers). |
| `--fusion-method` | `max` | How to evaluate excitement. Choices: `max` (either signal triggers excitement) or `classic` (rewards co-occurrence of both). |
| `--scene-threshold` | `27.0` | Sensitivity threshold for PySceneDetect. Lower values produce more candidate cuts. |
| `--output-dir` | *Auto* | Base output folder. Defaults to `output/<movie_basename>/`. |
| `--start` | *Start of movie* | Restrict candidate search to moments at/after this time (`H:MM:SS`, `M:SS`, or seconds). |
| `--end` | *End of movie* | Restrict candidate search to moments at/before this time (`H:MM:SS`, `M:SS`, or seconds). |

### Tuning Clip Quality vs. Quantity (`--min-sigma`)
`-n` is a ceiling, not a guarantee — clips are only produced for moments that are genuine statistical standouts. Adjust `--min-sigma` to trade off strictness:
* **Stricter (fewer, higher-confidence "hooky" clips)**:
  ```bash
  python main.py path/to/movie.mp4 -n 5 --min-sigma 1.5
  ```
* **More permissive (closer to legacy "always fill n" behavior)**:
  ```bash
  python main.py path/to/movie.mp4 -n 5 --min-sigma 0.0
  ```

### Tuning Scoring Weights (Max & Classic Fusion)
You can shift the algorithm's sensitivity using weights:
* **Audio-heavy (e.g., action beats, jump scares)**:
  ```bash
  python main.py path/to/movie.mp4 --w-audio 0.8 --w-light 0.2
  ```
* **Visual-heavy (e.g., dramatic scene transitions, visual flashes)**:
  ```bash
  python main.py path/to/movie.mp4 --w-audio 0.1 --w-light 0.9
  ```

### Classic Co-occurrence Tuning (Only applicable when `--fusion-method classic`)
* `--bonus-factor` (default `0.5`): Adjusts the co-occurrence bonus weight.
* `--sigma-threshold` (default `1.0`): The Z-score threshold that both signals must exceed to trigger the co-occurrence bonus.

---

## Development & Verification

To run automated checks and tests:
* **Formatting**: `black .`
* **Linting**: `ruff check .`
* **Run Tests**: `pytest` (or `PYTHONPATH=. pytest`)
