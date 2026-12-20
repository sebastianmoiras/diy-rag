import os
from contextlib import contextmanager
from functools import lru_cache

import psycopg2
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

REQUIRED_ENV = ["OPENAI_API_KEY", "DATABASE_URL"]

# Supabase puts pgvector in the "extensions" schema; the table lives in "diyrag".
SEARCH_PATH = "diyrag, extensions, public"


class Resources:

    def __init__(self):
        missing = [name for name in REQUIRED_ENV if not os.getenv(name)]
        if missing:
            raise RuntimeError(f"Environment variable belum diset: {', '.join(missing)}")

        self.embeddings_model = os.getenv("EMBEDDINGS_MODEL", "text-embedding-3-small")
        self.chat_model = os.getenv("CHAT_MODEL", "gpt-4o-mini")
        self.max_context_chunks = 30

        # OpenAI by default. OPENAI_BASE_URL can point at any OpenAI-compatible API
        # (e.g. https://openrouter.ai/api/v1) without code changes.
        self.llm_client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            timeout=60,
            max_retries=2,
        )

        url = os.getenv("DATABASE_URL")
        if url.startswith("postgres://"):
            url = "postgresql://" + url[len("postgres://"):]
        self.database_url = url
        self.sslmode = os.getenv("DB_SSLMODE", "require")

    @contextmanager
    def db(self):
        """One short transaction on a fresh connection.

        Serverless (Vercel) keeps no long-lived process, so the Supabase transaction pooler
        (port 6543) does the pooling. Commits on success, rolls back on error, always closes.
        """
        conn = psycopg2.connect(self.database_url, sslmode=self.sslmode, connect_timeout=10)
        try:
            with conn:
                with conn.cursor() as cur:
                    # LOCAL: lasts for this transaction only, which is what the pooler keeps.
                    cur.execute(f"SET LOCAL search_path = {SEARCH_PATH}")
                    yield cur
        finally:
            conn.close()


@lru_cache(maxsize=1)
def _resources() -> Resources:
    return Resources()


def get_resources() -> Resources:
    """FastAPI dependency. Lazy + cached, so it also works where lifespan events do not run (serverless)."""
    return _resources()
