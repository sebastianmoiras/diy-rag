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

from resources import Resources, get_resources

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("diy_rag")

# Vercel rejects request bodies above ~4.5 MB, so stay under that by default.
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "4")) * 1024 * 1024
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "1500"))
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
        raise HTTPException(status_code=400, detail="Header X-Session-Id wajib diisi (8-64 karakter huruf/angka/-).")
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
            raise HTTPException(status_code=400, detail="PDF ini diproteksi password dan tidak bisa dibaca.")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="File bukan PDF yang valid atau rusak.")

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
        raise HTTPException(status_code=400, detail="Hanya file PDF yang didukung.")

    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File terlalu besar (maks {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")

    full_text, page_count = extract_pdf_text(contents)
    if not full_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Tidak ada teks yang bisa diekstrak. PDF hasil scan (gambar) belum didukung.",
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_text(full_text)
    if len(chunks) > MAX_CHUNKS:
        raise HTTPException(status_code=413, detail=f"Dokumen terlalu panjang ({len(chunks)} potongan, maks {MAX_CHUNKS}).")

    try:
        embeddings = embed_texts(resources, chunks)
    except Exception:
        logger.exception("Embedding failed")
        raise HTTPException(status_code=502, detail="Gagal membuat embedding. Coba lagi sebentar lagi.")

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
        raise HTTPException(status_code=502, detail="Gagal menyimpan dokumen ke database.")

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
        raise HTTPException(status_code=502, detail="Gagal menghapus dokumen.")
    return {"message": "Document cleared"}


@app.post("/chat")
def chat(
    request: ChatRequest,
    session_id: str = Depends(get_session_id),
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
        raise HTTPException(status_code=400, detail="Belum ada dokumen yang di-upload.")

    try:
        query_embedding = to_pgvector(embed_texts(resources, [request.message])[0])

        # Small documents hand over the whole thing; large ones are bounded to max_context_chunks.
        with resources.db() as cur:
            cur.execute(
                "SELECT content FROM diyrag.chunks WHERE session_id = %s "
                "ORDER BY embedding <=> %s::vector LIMIT %s",
                (session_id, query_embedding, resources.max_context_chunks),
            )
            results = [row[0] for row in cur.fetchall()]
    except Exception:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=502, detail="Gagal mencari konteks dokumen. Coba lagi.")

    context = "\n\n---\n\n".join(results)

    system_prompt = (
        "You are a helpful assistant that answers questions using only the "
        "context below, extracted from a document the user uploaded. "
        "If the answer isn't in the context, say you don't know. "
        "Reply in the same language as the user's question.\n\n"
        f"Context:\n{context}"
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
            yield "\n\n⚠️ Jawaban terputus karena error di server. Coba kirim ulang pertanyaannya."

    return StreamingResponse(generate(), media_type="text/plain; charset=utf-8")
