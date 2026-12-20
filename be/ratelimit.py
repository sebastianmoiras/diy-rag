"""Daily question limits for the public demo, stored in Supabase (see supabase/ratelimit.sql in the
text-to-query repo; both demos share one Supabase project).

The frontend calls this API from Streamlit's servers, so it passes the visitor's IP in X-Client-Id.
- RATE_LIMIT_PER_DAY questions per visitor (default 3)
- RATE_LIMIT_GLOBAL_PER_DAY questions for everyone together (default 300), a hard cost cap that
  also holds if someone calls the API directly with made-up client ids.
If APP_TOKEN is set, requests must send it in X-App-Token (set the same value in the frontend).
"""
import hashlib
import hmac
import logging
import os

from fastapi import Depends, Header, HTTPException

from resources import Resources, get_resources

logger = logging.getLogger(__name__)

APP_NAME = "diy-rag"
PER_DAY = int(os.getenv("RATE_LIMIT_PER_DAY", "3"))
GLOBAL_PER_DAY = int(os.getenv("RATE_LIMIT_GLOBAL_PER_DAY", "300"))
APP_TOKEN = os.getenv("APP_TOKEN", "")
GLOBAL_KEY = "__global__"


def _hit(resources: Resources, key: str, limit: int, consume: bool) -> int:
    with resources.db() as cur:
        cur.execute("SELECT ratelimit.hit(%s, %s, %s, %s)", (APP_NAME, key, limit, consume))
        return cur.fetchone()[0]


def check_token(x_app_token: str | None = Header(default=None)) -> None:
    if APP_TOKEN and not hmac.compare_digest(x_app_token or "", APP_TOKEN):
        raise HTTPException(status_code=401, detail="Missing or wrong X-App-Token.")


def client_key(
    x_client_id: str | None = Header(default=None),
    x_session_id: str | None = Header(default=None),
) -> str:
    # Older frontends only send the session id; better than nothing.
    client_id = (x_client_id or x_session_id or "").strip()[:200]
    if not client_id:
        raise HTTPException(status_code=400, detail="X-Client-Id header is required.")
    return hmac.new(APP_TOKEN.encode() or b"diyrag", client_id.encode(), hashlib.sha256).hexdigest()


def remaining(key: str = Depends(client_key), resources: Resources = Depends(get_resources)) -> int:
    if PER_DAY <= 0:
        return -1
    try:
        return _hit(resources, key, PER_DAY, consume=False)
    except Exception:
        logger.exception("Rate limit lookup failed")
        return PER_DAY


def consume(key: str = Depends(client_key), resources: Resources = Depends(get_resources)) -> int:
    """FastAPI dependency: use one question, or answer 429. Returns how many are left."""
    if PER_DAY <= 0:
        return -1
    try:
        left = _hit(resources, key, PER_DAY, consume=True)
        if left < 0:
            raise HTTPException(
                status_code=429,
                detail=f"You've used your {PER_DAY} free questions for today. Come back tomorrow!",
            )
        if GLOBAL_PER_DAY > 0 and _hit(resources, GLOBAL_KEY, GLOBAL_PER_DAY, consume=True) < 0:
            raise HTTPException(
                status_code=429,
                detail="The demo has reached its daily question limit. Please try again tomorrow.",
            )
        return left
    except HTTPException:
        raise
    except Exception:
        # Fail closed: an unbounded LLM bill is worse than a paused demo.
        logger.exception("Rate limit check failed")
        raise HTTPException(status_code=503, detail="Couldn't check the question limit. Try again shortly.")
