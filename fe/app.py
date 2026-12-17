import os
import uuid

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
MAX_UPLOAD_MB = 4
ERROR_MARK = "⚠️"

st.set_page_config(page_title="DIY RAG", page_icon="📄", layout="centered")
st.header("Chat with your PDF")

# The session id lives in the URL, so a page refresh keeps the same document.
if "sid" not in st.query_params:
    st.query_params["sid"] = uuid.uuid4().hex
SESSION_ID = st.query_params["sid"]
HEADERS = {"X-Session-Id": SESSION_ID}


def error_detail(response: requests.Response) -> str:
    try:
        return str(response.json().get("detail", response.text))
    except ValueError:
        return response.text or f"HTTP {response.status_code}"


if "ingested" not in st.session_state:
    st.session_state.ingested = False
    st.session_state.document_name = None
    try:
        status = requests.get(f"{API_BASE_URL}/documents/status", headers=HEADERS, timeout=10).json()
        st.session_state.ingested = status.get("ingested", False)
        st.session_state.document_name = status.get("filename")
    except (requests.RequestException, ValueError):
        pass

if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def clear_all():
    try:
        requests.delete(f"{API_BASE_URL}/documents", headers=HEADERS, timeout=15)
    except requests.RequestException:
        pass
    st.session_state.ingested = False
    st.session_state.document_name = None
    st.session_state.pdf_bytes = None
    st.session_state.chat_history = []


def stream_chat_response(message, history):
    try:
        response = requests.post(
            f"{API_BASE_URL}/chat",
            json={"message": message, "history": history},
            headers=HEADERS,
            stream=True,
            timeout=120,
        )
    except requests.RequestException:
        yield f"{ERROR_MARK} Tidak bisa terhubung ke backend di {API_BASE_URL}."
        return

    if response.status_code != 200:
        yield f"{ERROR_MARK} {error_detail(response)}"
        return

    response.encoding = "utf-8"
    for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
        if chunk:
            yield chunk


with st.sidebar:
    st.subheader("Dokumen")
    if st.session_state.ingested:
        st.write(st.session_state.document_name or "Dokumen sebelumnya")
        if st.button("Ganti / hapus dokumen"):
            clear_all()
            st.rerun()
        if st.session_state.chat_history and st.button("Bersihkan chat"):
            st.session_state.chat_history = []
            st.rerun()
    else:
        st.caption("Belum ada dokumen.")
    st.caption(f"Maks {MAX_UPLOAD_MB} MB per PDF. Dokumen dihapus otomatis setelah 24 jam.")


if not st.session_state.ingested:
    st.write("Mulai dengan meng-upload PDF, lalu tanyakan apa saja tentang isinya.")

    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])

    if uploaded_file is not None:
        size_mb = uploaded_file.size / (1024 * 1024)
        too_big = size_mb > MAX_UPLOAD_MB
        if too_big:
            st.error(f"File {size_mb:.1f} MB terlalu besar. Maksimal {MAX_UPLOAD_MB} MB.")
        else:
            st.pdf(uploaded_file)

        if st.button("Ingest", disabled=too_big, type="primary"):
            file_bytes = uploaded_file.getvalue()
            files = {"file": (uploaded_file.name, file_bytes, "application/pdf")}

            with st.spinner("Membaca dan mengindeks dokumen..."):
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/documents", files=files, headers=HEADERS, timeout=180
                    )
                except requests.RequestException:
                    st.error(f"Tidak bisa terhubung ke backend di {API_BASE_URL}.")
                    response = None

            if response is not None:
                if response.status_code == 200:
                    data = response.json()
                    st.session_state.ingested = True
                    st.session_state.document_name = uploaded_file.name
                    st.session_state.pdf_bytes = file_bytes
                    st.session_state.chat_history = []
                    st.session_state.flash = (
                        f"Dokumen siap: {data.get('pages', '?')} halaman, {data['chunks_indexed']} potongan teks."
                    )
                    st.rerun()
                else:
                    st.error(f"Gagal memproses dokumen: {error_detail(response)}")
else:
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))

    if st.session_state.pdf_bytes:
        with st.expander("Lihat PDF", expanded=False):
            st.pdf(st.session_state.pdf_bytes)

    st.subheader("Tanya dokumenmu")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_input = st.chat_input("Tanyakan sesuatu tentang dokumenmu...")
    if user_input:
        history = list(st.session_state.chat_history)

        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            answer = st.write_stream(stream_chat_response(user_input, history))

        # Errors are shown but never stored, so they do not poison the next request's context.
        if not str(answer).startswith(ERROR_MARK):
            st.session_state.chat_history.append({"role": "user", "content": user_input})
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
