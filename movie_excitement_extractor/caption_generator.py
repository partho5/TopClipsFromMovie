"""
Generates a Facebook video caption from a movie's file_info.json metadata,
using the Groq API (free tier). Falls back to a fixed template if the API
key is missing or the call fails for any reason, so scheduling never blocks
on caption generation.
"""
import os
import re
import json
import logging
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv

logger = logging.getLogger("movie_excitement_extractor")

# Non-reasoning instruct model -- fast, free-tier friendly, no chain-of-thought
# preamble to strip out of the response.
GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
ENV_GROQ_KEY = "GROQ_API_KEY"

MOVIE_INFO_FILENAME = "file_info.json"

# Facebook's hard limit on video description length.
FACEBOOK_DESCRIPTION_MAX_LEN = 63206

_MARKDOWN_SYMBOLS_RE = re.compile(r"[*_`#>~\[\]]")


def load_movie_info(movie_path: str) -> Dict[str, Any]:
    """
    Loads the sibling file_info.json describing the movie at movie_path
    (e.g. assets/ikka/Ikka.mkv -> assets/ikka/file_info.json). Returns an
    empty dict if no such file exists.
    """
    info_path = os.path.join(os.path.dirname(movie_path), MOVIE_INFO_FILENAME)
    if not os.path.exists(info_path):
        logger.warning(f"caption_generator: no {MOVIE_INFO_FILENAME} found next to {movie_path}.")
        return {}

    with open(info_path, "r") as f:
        return json.load(f)


def _fallback_caption(movie_info: Dict[str, Any]) -> str:
    name = movie_info.get("movieName") or "This movie"
    year = movie_info.get("year")
    year_part = f" {year}" if year else ""
    return (
        f'{name}{year_part} is a super hit film. this is just a trailer. '
        f'for full movie comment "Full Movie Link".'
    )


def _sanitize_caption(text: str) -> str:
    text = _MARKDOWN_SYMBOLS_RE.sub("", text)
    text = " ".join(text.split())
    return text[:FACEBOOK_DESCRIPTION_MAX_LEN]


def generate_caption(movie_info: Dict[str, Any], env_path: Optional[str] = None) -> str:
    """
    Asks Groq for a plain-sentence Facebook caption built from movie_info
    (movieName, year, genre, casts, etc.). Falls back to a fixed template on
    any failure (missing key, network error, malformed response) so this
    never raises.
    """
    load_dotenv(dotenv_path=env_path, override=False)
    api_key = os.environ.get(ENV_GROQ_KEY)
    if not api_key:
        logger.warning("caption_generator: GROQ_API_KEY not set; using fallback caption.")
        return _fallback_caption(movie_info)

    name = movie_info.get("movieName", "")
    year = movie_info.get("year", "")
    genre = ", ".join(movie_info.get("genre") or [])
    casts = movie_info.get("casts", "")

    prompt = (
        "Write a single short, exciting Facebook video caption (one or two plain sentences) "
        f"for a movie trailer clip. Movie: {name} ({year}). Genre: {genre}. Cast: {casts}. "
        "Do not use any markdown symbols (no asterisks, underscores, hashes, backticks). "
        "Do not use hashtags or emojis. Reply with only the caption itself, nothing else. "
        'End the caption by telling viewers to comment "Full Movie Link" to get the full movie.'
    )

    try:
        resp = requests.post(
            GROQ_API_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.7,
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        caption = data["choices"][0]["message"]["content"]
        caption = _sanitize_caption(caption)
        if not caption:
            raise ValueError("Groq returned an empty caption.")
        return caption
    except Exception as e:
        logger.warning(f"caption_generator: Groq API call failed ({e}); using fallback caption.")
        return _fallback_caption(movie_info)
