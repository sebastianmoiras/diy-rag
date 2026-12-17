import os
from functools import lru_cache

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

load_dotenv()

REQUIRED_ENV = ["OPENROUTER_API_KEY", "EMBEDDINGS_MODEL", "CHAT_MODEL", "QDRANT_URL"]


class Resources:

    def __init__(self):
        missing = [name for name in REQUIRED_ENV if not os.getenv(name)]
        if missing:
            raise RuntimeError(f"Environment variable belum diset: {', '.join(missing)}")

        self.embeddings_model = os.getenv("EMBEDDINGS_MODEL")
        self.chat_model = os.getenv("CHAT_MODEL")
        # One shared collection, every point tagged with its session_id. The old code used a single
        # collection holding a single document, so any visitor's upload wiped everyone else's.
        self.collection_name = os.getenv("COLLECTION_NAME", "diy_rag_sessions")
        self.max_context_chunks = 30

        self.openrouter_client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY"),
            timeout=60,
            max_retries=2,
        )
        self.qdrant = QdrantClient(
            url=os.getenv("QDRANT_URL"),
            api_key=os.getenv("QDRANT_API_KEY"),
            timeout=30,
        )


@lru_cache(maxsize=1)
def _resources() -> Resources:
    return Resources()


def get_resources() -> Resources:
    """FastAPI dependency. Lazy + cached, so it also works where lifespan events do not run (serverless)."""
    return _resources()
