import logging
from typing import List
from scenedetect import detect, ContentDetector

logger = logging.getLogger("movie_excitement_extractor")

def find_scenes(video_path: str, threshold: float = 27.0) -> List[float]:
    """
    Finds scene cuts in the video using ContentDetector.
    Returns a list of scene cut timestamps (in seconds).
    """
    logger.info(f"Running PySceneDetect ContentDetector on {video_path} with threshold={threshold}")
    try:
        scene_list = detect(video_path, ContentDetector(threshold=threshold))
        # Each item in scene_list is a tuple of (start_timecode, end_timecode)
        # We extract the start of each scene (excluding the very start of the movie, which is 0.0)
        timestamps = []
        for scene in scene_list:
            start_sec = scene[0].get_seconds()
            if start_sec > 0.0:
                timestamps.append(start_sec)
        
        logger.info(f"Detected {len(timestamps)} candidate scene cuts.")
        return sorted(timestamps)
    except Exception as e:
        logger.error(f"Error during scene detection: {e}. Returning empty candidate list.")
        return []
