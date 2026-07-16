"""
Generates a Facebook video caption from a movie's file_info.json metadata,
using the Groq API (free tier). Falls back to a fixed template if the API
key is missing or the call fails for any reason, so scheduling never blocks
on caption generation.

Caption format (3 lines, rendered as separate lines on Facebook):
  Line 1: Movie name
  Line 2: Short exciting commentary in simple English (includes cast if available)
  Line 3: "Comment Full Movie Link"
"""
import os
import re
import json
import logging
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv

logger = logging.getLogger("movie_excitement_extractor")

GROQ_MODEL = "llama-3.3-70b-versatile"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
ENV_GROQ_KEY = "GROQ_API_KEY"

MOVIE_INFO_FILENAME = "file_info.json"

FACEBOOK_DESCRIPTION_MAX_LEN = 63206

_MARKDOWN_SYMBOLS_RE = re.compile(r"[*_`#>~\[\]]")

_CTA_LINE = "Comment Full Movie Link"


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
    lines = [
        name,
        "Very good movie. You will love it.",
        _CTA_LINE,
    ]
    return "\n".join(lines)


def _sanitize_line(text: str) -> str:
    text = _MARKDOWN_SYMBOLS_RE.sub("", text)
    return " ".join(text.split())


def _generate_commentary(
    name: str,
    year: str,
    genre: str,
    casts: str,
    api_key: str,
) -> Optional[str]:
    """Calls Groq to get one short exciting sentence about the movie. Returns None on failure."""
    cast_instruction = (
        f"You must say the actor names ({casts}) in the sentence. "
        if casts else ""
    )
    prompt = (
        f"Write one short exciting sentence about the movie \"{name}\" for a Facebook video post. "
        "Use very simple English words. Easy to understand for people who know basic English only. "
        f"{cast_instruction}"
        "Do not use markdown, hashtags, or emojis. "
        "Reply with only the sentence. Nothing else. "
        f"Movie: {name} ({year}). Genre: {genre}. Cast: {casts}."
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
        commentary = data["choices"][0]["message"]["content"]
        commentary = _sanitize_line(commentary)
        return commentary if commentary else None
    except Exception as e:
        logger.warning(f"caption_generator: Groq API call failed ({e}); skipping commentary line.")
        return None


def generate_caption(movie_info: Dict[str, Any], env_path: Optional[str] = None) -> str:
    """
    Builds a 3-line Facebook caption:
      Line 1: movie name
      Line 2: LLM-generated exciting commentary in simple English (skipped if no metadata or API fails)
      Line 3: "Comment Full Movie Link"
    Falls back gracefully on any failure.
    """
    load_dotenv(dotenv_path=env_path, override=False)
    api_key = os.environ.get(ENV_GROQ_KEY)

    name = movie_info.get("movieName") or "This movie"
    year = movie_info.get("year", "")
    genre = ", ".join(movie_info.get("genre") or [])
    casts = movie_info.get("casts", "")

    commentary = None
    has_enough_metadata = bool(name and name != "This movie")

    if api_key and has_enough_metadata:
        commentary = _generate_commentary(name, year, genre, casts, api_key)
    elif not api_key:
        logger.warning("caption_generator: GROQ_API_KEY not set; using fallback caption.")
        return _fallback_caption(movie_info)

    lines = [name]
    if commentary:
        lines.append(commentary)
    lines.append(_CTA_LINE)

    caption = "\n".join(lines)
    return caption[:FACEBOOK_DESCRIPTION_MAX_LEN]
