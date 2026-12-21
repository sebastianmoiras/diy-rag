import logging
import os
import re
import uuid
from io import BytesIO
from typing import Literal

import pypdf
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_text_splitters import RecursiveCharacterTextSplitter
from psycopg2.extras import execute_values
from pydantic import BaseModel, Field

import ratelimit
from resources import Resources, get_resources

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("diy_rag")

# Vercel rejects request bodies above ~4.5 MB, so stay under that by default.
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "4")) * 1024 * 1024
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "1500"))
# Documents up to this size go to the model whole (~30k tokens); longer ones use vector search.
FULL_DOC_MAX_CHARS = int(os.getenv("FULL_DOC_MAX_CHARS", "120000"))
EMBED_BATCH_SIZE = 64
INSERT_BATCH_SIZE = 100
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_HOURS", "24")) * 3600
MAX_HISTORY_MESSAGES = 10
MAX_MESSAGE_CHARS = 4000

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9-]{8,64}$")

app = FastAPI(title="DIY RAG")

_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    history: list[ChatMessage] = []


def get_session_id(x_session_id: str | None = Header(default=None)) -> str:
    if not x_session_id or not SESSION_ID_RE.match(x_session_id):
        raise HTTPException(status_code=400, detail="The X-Session-Id header is required (8-64 letters, digits or dashes).")
    return x_session_id


def to_pgvector(values: list[float]) -> str:
    """pgvector's text format, e.g. '[0.1,0.2]', so no extra driver adapter is needed."""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def purge_stale(cur) -> None:
    """Public deployment: drop sessions older than the TTL so the table does not grow forever."""
    cur.execute(
        "DELETE FROM diyrag.chunks WHERE created_at < now() - make_interval(secs => %s)",
        (SESSION_TTL_SECONDS,),
    )


def embed_texts(resources: Resources, texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        response = resources.llm_client.embeddings.create(model=resources.embeddings_model, input=batch)
        vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
    return vectors


def extract_pdf_text(contents: bytes) -> tuple[str, int]:
    try:
        reader = pypdf.PdfReader(BytesIO(contents))
        if reader.is_encrypted and not reader.decrypt(""):
            raise HTTPException(status_code=400, detail="This PDF is password-protected and can't be read.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="This file isn't a valid PDF, or it's damaged.")

    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            logger.warning("Skipping a page that could not be parsed")
            pages.append("")

    return "\n".join(pages), len(reader.pages)


@app.get("/health-check")
def health_check():
    return {"message": "Endpoint Healthy"}


@app.post("/documents")
def upload_document(
    file: UploadFile = File(...),
    session_id: str = Depends(get_session_id),
    resources: Resources = Depends(get_resources),
):
    filename = file.filename or "document.pdf"
    if file.content_type not in ("application/pdf", "application/octet-stream", None) and not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File is too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")

    full_text, page_count = extract_pdf_text(contents)
    if not full_text.strip():
        raise HTTPException(
            status_code=400,
            detail="No text could be extracted. Scanned (image-only) PDFs aren't supported yet.",
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_text(full_text)
    if len(chunks) > MAX_CHUNKS:
        raise HTTPException(status_code=413, detail=f"Document is too long ({len(chunks)} chunks, max {MAX_CHUNKS}).")

    try:
        embeddings = embed_texts(resources, chunks)
    except Exception:
        logger.exception("Embedding failed")
        raise HTTPException(status_code=502, detail="Couldn't create embeddings. Please try again shortly.")

    document_id = str(uuid.uuid4())
    rows = [
        (str(uuid.uuid4()), session_id, document_id, filename, i, chunk.replace("\x00", ""), to_pgvector(emb))
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
    ]

    try:
        # One transaction: the old document is only gone once the new one is fully stored.
        with resources.db() as cur:
            purge_stale(cur)
            # One document per session: replace this session's previous upload, leave everyone else's alone.
            cur.execute("DELETE FROM diyrag.chunks WHERE session_id = %s", (session_id,))
            execute_values(
                cur,
                "INSERT INTO diyrag.chunks "
                "(id, session_id, document_id, filename, chunk_index, content, embedding) VALUES %s",
                rows,
                template="(%s::uuid, %s, %s::uuid, %s, %s, %s, %s::vector)",
                page_size=INSERT_BATCH_SIZE,
            )
    except Exception:
        logger.exception("Database write failed")
        raise HTTPException(status_code=502, detail="Couldn't save the document.")

    return {
        "document_id": document_id,
        "filename": filename,
        "pages": page_count,
        "chunks_indexed": len(chunks),
    }


@app.get("/documents/status")
def documents_status(
    session_id: str = Depends(get_session_id),
    resources: Resources = Depends(get_resources),
):
    try:
        with resources.db() as cur:
            cur.execute("SELECT filename FROM diyrag.chunks WHERE session_id = %s LIMIT 1", (session_id,))
            row = cur.fetchone()
    except Exception:
        logger.exception("Status check failed")
        raise HTTPException(status_code=502, detail="Database tidak dapat dihubungi.")

    if not row:
        return {"ingested": False}
    return {"ingested": True, "filename": row[0]}


@app.delete("/documents")
def clear_documents(
    session_id: str = Depends(get_session_id),
    resources: Resources = Depends(get_resources),
):
    try:
        with resources.db() as cur:
            cur.execute("DELETE FROM diyrag.chunks WHERE session_id = %s", (session_id,))
    except Exception:
        logger.exception("Clearing documents failed")
        raise HTTPException(status_code=502, detail="Couldn't delete the document.")
    return {"message": "Document cleared"}


@app.get("/quota", dependencies=[Depends(ratelimit.check_token)])
def quota(left: int = Depends(ratelimit.remaining)):
    return {"remaining": left, "limit": ratelimit.PER_DAY}


@app.post("/chat", dependencies=[Depends(ratelimit.check_token)])
def chat(
    request: ChatRequest,
    session_id: str = Depends(get_session_id),
    client: str = Depends(ratelimit.client_key),
    resources: Resources = Depends(get_resources),
):
    try:
        with resources.db() as cur:
            cur.execute("SELECT EXISTS (SELECT 1 FROM diyrag.chunks WHERE session_id = %s)", (session_id,))
            has_document = cur.fetchone()[0]
    except Exception:
        logger.exception("Document check failed")
        raise HTTPException(status_code=502, detail="Database tidak dapat dihubungi.")

    if not has_document:
        raise HTTPException(status_code=400, detail="No document has been uploaded yet.")

    # Counted only once the question can actually be answered.
    left = ratelimit.consume(client, resources)

    try:
        with resources.db() as cur:
            cur.execute(
                "SELECT max(filename), coalesce(sum(length(content)), 0) FROM diyrag.chunks WHERE session_id = %s",
                (session_id,),
            )
            filename, total_chars = cur.fetchone()

            partial = total_chars > FULL_DOC_MAX_CHARS
            if not partial:
                # The whole document fits in the model's context: give it all, no retrieval needed.
                cur.execute(
                    "SELECT content FROM diyrag.chunks WHERE session_id = %s ORDER BY chunk_index",
                    (session_id,),
                )
            else:
                # Too long to send whole: pick the most relevant chunks, kept in document order.
                query_embedding = to_pgvector(embed_texts(resources, [request.message])[0])
                cur.execute(
                    "SELECT content FROM ("
                    "  SELECT content, chunk_index FROM diyrag.chunks WHERE session_id = %s "
                    "  ORDER BY embedding <=> %s::vector LIMIT %s"
                    ") top ORDER BY chunk_index",
                    (session_id, query_embedding, resources.max_context_chunks),
                )
            results = [row[0] for row in cur.fetchall()]
    except Exception:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=502, detail="Couldn't read the document. Please try again.")

    context = "\n\n".join(results)
    scope = " (only the parts most relevant to the question, because the document is long)" if partial else ""
    system_prompt = (
        f'The user uploaded a document, "{filename}". Its text is below{scope}. '
        "Use it to answer the user's questions.\n\n"
        f"<document>\n{context}\n</document>\n\n"
        "Always reply in the same language as the user's latest message (an English question gets an English "
        "answer), even when the document is written in another language."
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend({"role": h.role, "content": h.content} for h in request.history[-MAX_HISTORY_MESSAGES:])
    messages.append({"role": "user", "content": request.message})

    def generate():
        try:
            stream = resources.llm_client.chat.completions.create(
                model=resources.chat_model,
                messages=messages,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        except Exception:
            logger.exception("Chat stream failed")
            yield "\n\n⚠️ The answer was cut off by a server error. Please send your question again."

    return StreamingResponse(
        generate(), media_type="text/plain; charset=utf-8", headers={"X-Questions-Remaining": str(left)}
    )
