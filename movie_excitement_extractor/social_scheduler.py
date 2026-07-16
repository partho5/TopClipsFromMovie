import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from . import tracking
from . import facebook_client
from . import caption_generator

logger = logging.getLogger("movie_excitement_extractor")

# Cadence configuration: which weekdays clips may be posted on, and what
# time slots to fill (in order) on each eligible day. "Next" time always
# advances strictly forward from the last scheduled post, cycling through
# time slots within a day before moving to the next eligible weekday.
_WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DEFAULT_DAYS_OF_WEEK = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
TIME_SLOTS = [
    "09:20", "10:20", "11:20", "12:20", "13:20", "14:20", 
    "15:20", "16:20", "17:20", "18:20", "19:20", "20:20", 
    "21:20", "22:20", "23:20", "00:20", "01:20"
]


def _parse_time_slot(slot: str) -> tuple:
    hour_str, minute_str = slot.strip().split(":")
    return int(hour_str), int(minute_str)


def compute_next_schedule_time(
    last_scheduled: Optional[datetime],
    days_of_week: List[str] = DEFAULT_DAYS_OF_WEEK,
    time_slots: List[str] = TIME_SLOTS,
    now: Optional[datetime] = None,
) -> datetime:
    """
    Computes the next posting datetime (UTC) at or after `last_scheduled`,
    restricted to `days_of_week` and cycling through `time_slots` (in the
    given order) on each eligible day. If `last_scheduled` is None, starts
    from `now` (or the current time).

    Always returns a strictly-later time than `last_scheduled` (or, if none
    exists yet, the next eligible slot from `now`).
    """
    if not days_of_week:
        raise ValueError("days_of_week must not be empty")
    if not time_slots:
        raise ValueError("time_slots must not be empty")

    eligible_weekdays = {_WEEKDAY_NAMES.index(d.strip()[:3].title()) for d in days_of_week}
    parsed_slots = sorted(_parse_time_slot(s) for s in time_slots)

    base = last_scheduled or now or datetime.now(timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=timezone.utc)

    candidate_day = base.date()
    for _ in range(8):  # at most one full week + start day to find a match
        if candidate_day.weekday() in eligible_weekdays:
            for hour, minute in parsed_slots:
                candidate = datetime(
                    candidate_day.year, candidate_day.month, candidate_day.day,
                    hour, minute, tzinfo=timezone.utc,
                )
                if candidate > base:
                    return candidate
        candidate_day = candidate_day + timedelta(days=1)

    raise RuntimeError("Could not find a next schedule slot (unreachable with valid inputs).")


def schedule_pending_clips(
    db_path: str = tracking.DEFAULT_DB_PATH,
    platform: str = "facebook",
    days_of_week: List[str] = DEFAULT_DAYS_OF_WEEK,
    time_slots: List[str] = TIME_SLOTS,
    env_path: Optional[str] = None,
    path_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    For every clip registered in the tracking DB that isn't scheduled yet,
    computes its next posting slot (walking the cadence forward from the
    last scheduled post for this platform) and uploads it to the Facebook
    Page as a native scheduled post -- Facebook holds and publishes it at
    that time, no local process needs to be running when it fires.

    `path_filter`, if given, restricts this run to clips whose clip_path or
    movie_path starts with it (e.g. "output/Ikka") -- useful for scheduling
    just one movie's clips separately from the rest of the tracking DB. The
    posting cadence itself (`last_scheduled`) is still tracked globally per
    platform regardless of this filter, so scoped runs don't cause the Page
    to get double-booked with clips from other runs.

    Returns the list of clips that were successfully scheduled.
    """
    pending = tracking.list_unscheduled_clips(db_path, path_filter=path_filter)
    if not pending:
        logger.info("social_scheduler: no unscheduled clips pending.")
        return []

    if platform != "facebook":
        raise ValueError(f"Unsupported platform: {platform!r} (only 'facebook' is implemented so far)")

    creds = facebook_client.load_credentials(env_path)
    missing = [k for k, v in creds.items() if not v]
    if missing:
        raise RuntimeError(
            f"Facebook credentials missing ({', '.join(missing)}). "
            f"Run the setup wizard first (e.g. `python main.py --facebook-setup`)."
        )

    last_scheduled_str = tracking.get_last_scheduled_time(db_path, platform)
    last_scheduled = datetime.fromisoformat(last_scheduled_str) if last_scheduled_str else None

    # Captions are generated once per movie (not per clip) and reused across
    # all of that movie's clips, to stay well within the Gemini free tier's
    # request-rate limits.
    caption_cache: Dict[str, str] = {}

    scheduled_clips = []
    for clip in pending:
        movie_path = clip["movie_path"]
        if movie_path not in caption_cache:
            movie_info = caption_generator.load_movie_info(movie_path)
            caption_cache[movie_path] = caption_generator.generate_caption(movie_info, env_path=env_path)
        description = caption_cache[movie_path]

        next_time = compute_next_schedule_time(last_scheduled, days_of_week, time_slots)
        try:
            post_id = facebook_client.upload_scheduled_video(
                page_id=creds["page_id"],
                page_access_token=creds["page_access_token"],
                video_path=clip["clip_path"],
                scheduled_publish_time=int(next_time.timestamp()),
                description=description,
            )
        except facebook_client.FacebookAPIError as e:
            logger.error(f"social_scheduler: failed to schedule {clip['clip_path']}: {e}")
            tracking.mark_failed(db_path, clip["id"], str(e))
            continue

        tracking.mark_scheduled(db_path, clip["id"], platform, next_time.isoformat())
        logger.info(f"social_scheduler: scheduled {clip['clip_path']} for {next_time.isoformat()} (post id {post_id})")
        scheduled_clips.append(clip)
        last_scheduled = next_time

    return scheduled_clips
