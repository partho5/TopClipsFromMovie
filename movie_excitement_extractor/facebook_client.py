"""
Facebook Page API client: token exchange (short-lived -> long-lived) and
scheduled video publishing via the Graph API.

Setup is a one-time, human-in-the-loop step (see `run_setup_wizard`). After
that, the stored Page Access Token is a long-lived token tied to the Page
(not the user's session) and does not expire under normal use, so no
recurring refresh job is needed. See README for the full walkthrough.
"""
import os
import time
import logging
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv, set_key, find_dotenv

logger = logging.getLogger("movie_excitement_extractor")

GRAPH_API_VERSION = "v21.0"
GRAPH_API_BASE = f"https://graph.facebook.com/{GRAPH_API_VERSION}"

ENV_APP_ID = "FACEBOOK_APP_ID"
ENV_APP_SECRET = "FACEBOOK_APP_SECRET"
ENV_PAGE_ID = "FACEBOOK_PAGE_ID"
ENV_PAGE_TOKEN = "FACEBOOK_PAGE_ACCESS_TOKEN"


class FacebookAPIError(Exception):
    """Raised when the Graph API returns an error response."""


def _raise_for_graph_error(response: requests.Response) -> None:
    if response.ok:
        return
    try:
        detail = response.json().get("error", {})
        message = detail.get("message", response.text)
    except ValueError:
        message = response.text
    raise FacebookAPIError(f"Facebook Graph API error ({response.status_code}): {message}")


def exchange_for_long_lived_user_token(app_id: str, app_secret: str, short_lived_token: str) -> str:
    """
    Exchanges a short-lived User Access Token (e.g. copy-pasted from the
    Graph API Explorer) for a long-lived one (~60 days). This is only an
    intermediate step used once during setup to mint the Page token.
    """
    resp = requests.get(
        f"{GRAPH_API_BASE}/oauth/access_token",
        params={
            "grant_type": "fb_exchange_token",
            "client_id": app_id,
            "client_secret": app_secret,
            "fb_exchange_token": short_lived_token,
        },
        timeout=30,
    )
    _raise_for_graph_error(resp)
    return resp.json()["access_token"]


def get_page_access_token(long_lived_user_token: str, page_id: str) -> str:
    """
    Uses a long-lived User Access Token to fetch this Page's Access Token via
    /me/accounts. A Page token derived from a long-lived User token inherits
    that long life and, unlike User tokens, does not carry a rolling expiry
    as long as the user's grant to the app remains valid -- so once stored,
    it does not need periodic renewal.
    """
    resp = requests.get(
        f"{GRAPH_API_BASE}/me/accounts",
        params={"access_token": long_lived_user_token},
        timeout=30,
    )
    _raise_for_graph_error(resp)
    pages = resp.json().get("data", [])
    for page in pages:
        if page.get("id") == page_id:
            return page["access_token"]
    available = ", ".join(p.get("id", "?") for p in pages) or "(none)"
    raise FacebookAPIError(
        f"Page id {page_id} not found among pages managed by this user. "
        f"Pages available to this token: {available}"
    )


def debug_token(token: str, app_id: str, app_secret: str) -> Dict[str, Any]:
    """Inspects a token's validity/expiry via the Graph API debug endpoint."""
    resp = requests.get(
        f"{GRAPH_API_BASE}/debug_token",
        params={
            "input_token": token,
            "access_token": f"{app_id}|{app_secret}",
        },
        timeout=30,
    )
    _raise_for_graph_error(resp)
    return resp.json().get("data", {})


def upload_scheduled_video(
    page_id: str,
    page_access_token: str,
    video_path: str,
    scheduled_publish_time: int,
    description: str = "",
) -> str:
    """
    Uploads a video to the Page as an unpublished post scheduled to go live
    at `scheduled_publish_time` (unix timestamp, UTC). Facebook itself holds
    and publishes it at that time -- no local process needs to be running
    when the time arrives.

    Returns the created video's id (post id).
    """
    with open(video_path, "rb") as video_file:
        resp = requests.post(
            f"{GRAPH_API_BASE}/{page_id}/videos",
            params={"access_token": page_access_token},
            data={
                "published": "false",
                "scheduled_publish_time": str(scheduled_publish_time),
                "description": description,
            },
            files={"source": video_file},
            timeout=300,
        )
    _raise_for_graph_error(resp)
    return resp.json()["id"]


def load_credentials(env_path: Optional[str] = None) -> Dict[str, Optional[str]]:
    """Loads Facebook credentials from the .env file into a dict."""
    load_dotenv(dotenv_path=env_path, override=True)
    return {
        "app_id": os.environ.get(ENV_APP_ID),
        "app_secret": os.environ.get(ENV_APP_SECRET),
        "page_id": os.environ.get(ENV_PAGE_ID),
        "page_access_token": os.environ.get(ENV_PAGE_TOKEN),
    }


def run_setup_wizard(env_path: str = ".env") -> None:
    """
    Interactive, one-time setup: walks the user through turning a
    short-lived token (copy-pasted from Facebook's Graph API Explorer) into
    a long-lived Page Access Token, then saves everything needed to .env.
    After this, no manual token refresh is ever required.
    """
    print("=" * 70)
    print("Facebook Page setup")
    print("=" * 70)
    print(
        "\nThis is a one-time setup. Afterwards the tool can post/schedule to "
        "your Page without you ever having to refresh a token again.\n"
    )
    print("Step 1: Create (or reuse) a Meta App")
    print("  1. Go to https://developers.facebook.com/apps and create an app")
    print("     (type: 'Business').")
    print("  2. In the app dashboard, add the 'Facebook Login' and note down:")
    print("     - App ID")
    print("     - App Secret (Settings -> Basic)")
    print()
    app_id = input("Paste your App ID: ").strip()
    app_secret = input("Paste your App Secret: ").strip()

    print("\nStep 2: Get a short-lived User Access Token with the right permissions")
    print("  1. Go to https://developers.facebook.com/tools/explorer/")
    print("  2. Select your app from the dropdown.")
    print("  3. Click 'Generate Access Token' and grant these permissions when")
    print("     prompted: pages_show_list, pages_read_engagement, pages_manage_posts")
    print("  4. Copy the generated token (it's short-lived, that's expected).")
    print()
    short_token = input("Paste the short-lived *User* Access Token, NOT *page* access token: ").strip()

    print("\nStep 3: Which Page do you want to post to?")
    print("  Find its numeric Page ID under Page -> About, or via")
    print("  https://developers.facebook.com/tools/explorer/ -> GET /me/accounts")
    print()
    page_id = input("Paste your Facebook Page ID: ").strip()

    print("\nExchanging your token for a long-lived one...")
    long_lived_user_token = exchange_for_long_lived_user_token(app_id, app_secret, short_token)

    info = debug_token(long_lived_user_token, app_id, app_secret)
    granted_scopes = set(info.get("scopes", []))
    required_scopes = {"pages_show_list", "pages_read_engagement", "pages_manage_posts"}
    missing_scopes = required_scopes - granted_scopes
    if missing_scopes:
        raise FacebookAPIError(
            f"The token you pasted is missing required permission(s): {', '.join(sorted(missing_scopes))}.\n"
            "This usually happens because clicking 'Generate Access Token' alone only grants basic "
            "scopes -- in the Graph API Explorer you must first click 'Add a Permission' (or the "
            "permissions dropdown) and check pages_show_list, pages_read_engagement, and "
            "pages_manage_posts, THEN click 'Generate Access Token' so Facebook prompts you to "
            "approve those specific permissions. Please regenerate the token with all three "
            "permissions checked and re-run --facebook-setup."
        )

    print("Token permissions look correct. Fetching the Page token...")
    page_token = get_page_access_token(long_lived_user_token, page_id)

    info = debug_token(page_token, app_id, app_secret)
    expires_at = info.get("expires_at", 0)
    expiry_desc = "never (no expiry)" if not expires_at else time.strftime(
        "%Y-%m-%d", time.localtime(expires_at)
    )
    print(f"\nSuccess. Page Access Token acquired (expires: {expiry_desc}).")

    resolved_env_path = env_path
    if not os.path.isabs(resolved_env_path):
        found = find_dotenv(usecwd=True)
        resolved_env_path = found or os.path.join(os.getcwd(), env_path)
    if not os.path.exists(resolved_env_path):
        open(resolved_env_path, "a").close()

    set_key(resolved_env_path, ENV_APP_ID, app_id)
    set_key(resolved_env_path, ENV_APP_SECRET, app_secret)
    set_key(resolved_env_path, ENV_PAGE_ID, page_id)
    set_key(resolved_env_path, ENV_PAGE_TOKEN, page_token)

    print(f"\nSaved credentials to {resolved_env_path}.")
    print("You will not need to repeat this process unless you revoke the app's access.")
