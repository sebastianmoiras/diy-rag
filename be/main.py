import logging
import os
import re
import time
import uuid
from io import BytesIO
from typing import Literal

import pypdf
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Range,
    VectorParams,
)

from resources import Resources, get_resources

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("diy_rag")

# Vercel rejects request bodies above ~4.5 MB, so stay under that by default.
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "4")) * 1024 * 1024
MAX_CHUNKS = int(os.getenv("MAX_CHUNKS", "1500"))
EMBED_BATCH_SIZE = 64
UPSERT_BATCH_SIZE = 100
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


def session_filter(session_id: str) -> Filter:
    return Filter(must=[FieldCondition(key="session_id", match=MatchValue(value=session_id))])


def ensure_collection(resources: Resources, vector_size: int) -> None:
    if resources.qdrant.collection_exists(resources.collection_name):
        return

    try:
        resources.qdrant.create_collection(
            collection_name=resources.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
    except Exception:
        # Another request may have created it a moment ago.
        if not resources.qdrant.collection_exists(resources.collection_name):
            raise

    for field, schema in (("session_id", PayloadSchemaType.KEYWORD), ("created_at", PayloadSchemaType.FLOAT)):
        try:
            resources.qdrant.create_payload_index(resources.collection_name, field_name=field, field_schema=schema)
        except Exception:
            logger.warning("Could not create payload index for %s (it may already exist)", field)


def purge_stale(resources: Resources) -> None:
    """Public deployment: drop sessions older than the TTL so the collection does not grow forever."""
    cutoff = time.time() - SESSION_TTL_SECONDS
    try:
        resources.qdrant.delete(
            collection_name=resources.collection_name,
            points_selector=FilterSelector(
                filter=Filter(must=[FieldCondition(key="created_at", range=Range(lt=cutoff))])
            ),
        )
    except Exception:
        logger.exception("Could not purge stale sessions")


def embed_texts(resources: Resources, texts: list[str]) -> list[list[float]]:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start:start + EMBED_BATCH_SIZE]
        response = resources.openrouter_client.embeddings.create(model=resources.embeddings_model, input=batch)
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
    created_at = time.time()

    try:
        ensure_collection(resources, len(embeddings[0]))
        purge_stale(resources)

        # One document per session: replace this session's previous upload, leave everyone else's alone.
        resources.qdrant.delete(
            collection_name=resources.collection_name,
            points_selector=FilterSelector(filter=session_filter(session_id)),
        )

        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=emb,
                payload={
                    "text": chunk,
                    "document_id": document_id,
                    "chunk_index": i,
                    "session_id": session_id,
                    "filename": filename,
                    "created_at": created_at,
                },
            )
            for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
        ]
        for start in range(0, len(points), UPSERT_BATCH_SIZE):
            resources.qdrant.upsert(
                collection_name=resources.collection_name,
                points=points[start:start + UPSERT_BATCH_SIZE],
            )
    except Exception:
        logger.exception("Qdrant write failed")
        raise HTTPException(status_code=502, detail="Gagal menyimpan dokumen ke vector database.")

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
        if not resources.qdrant.collection_exists(resources.collection_name):
            return {"ingested": False}

        points, _ = resources.qdrant.scroll(
            collection_name=resources.collection_name,
            scroll_filter=session_filter(session_id),
            limit=1,
            with_payload=["filename"],
        )
    except Exception:
        logger.exception("Status check failed")
        raise HTTPException(status_code=502, detail="Vector database tidak dapat dihubungi.")

    if not points:
        return {"ingested": False}
    return {"ingested": True, "filename": points[0].payload.get("filename")}


@app.delete("/documents")
def clear_documents(
    session_id: str = Depends(get_session_id),
    resources: Resources = Depends(get_resources),
):
    try:
        if resources.qdrant.collection_exists(resources.collection_name):
            resources.qdrant.delete(
                collection_name=resources.collection_name,
                points_selector=FilterSelector(filter=session_filter(session_id)),
            )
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
        if not resources.qdrant.collection_exists(resources.collection_name):
            raise HTTPException(status_code=400, detail="Belum ada dokumen yang di-upload.")

        total_chunks = resources.qdrant.count(
            collection_name=resources.collection_name,
            count_filter=session_filter(session_id),
            exact=True,
        ).count
    except HTTPException:
        raise
    except Exception:
        logger.exception("Qdrant count failed")
        raise HTTPException(status_code=502, detail="Vector database tidak dapat dihubungi.")

    if total_chunks == 0:
        raise HTTPException(status_code=400, detail="Belum ada dokumen yang di-upload.")

    try:
        query_embedding = embed_texts(resources, [request.message])[0]

        # Small documents hand over the whole thing; large ones are bounded to max_context_chunks.
        limit = min(resources.max_context_chunks, total_chunks)
        results = resources.qdrant.query_points(
            collection_name=resources.collection_name,
            query=query_embedding,
            query_filter=session_filter(session_id),
            limit=limit,
        ).points
    except Exception:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=502, detail="Gagal mencari konteks dokumen. Coba lagi.")

    context = "\n\n---\n\n".join(point.payload["text"] for point in results)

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
            stream = resources.openrouter_client.chat.completions.create(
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
