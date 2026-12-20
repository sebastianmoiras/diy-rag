import os
import uuid

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
APP_TOKEN = os.getenv("APP_TOKEN", "")
MAX_UPLOAD_MB = 4
ERROR_MARK = "⚠️"

st.set_page_config(page_title="DIY RAG", page_icon="📄", layout="centered")
st.header("Chat with your PDF")

# The session id lives in the URL, so a page refresh keeps the same document.
if "sid" not in st.query_params:
    st.query_params["sid"] = uuid.uuid4().hex
SESSION_ID = st.query_params["sid"]


# A random id kept in the visitor's browser (localStorage), so a refresh or a new tab doesn't reset
# their daily question count. On Streamlit Cloud the server can't see visitors' real IPs.
_VISITOR_JS = """
export default function(component) {
    const { setStateValue } = component;
    let id = null;
    try {
        id = window.localStorage.getItem("diyrag_visitor_id");
        if (!id) {
            id = crypto.randomUUID();
            window.localStorage.setItem("diyrag_visitor_id", id);
        }
    } catch (e) {
        id = null;
    }
    if (id) setStateValue("visitor", id);
}
"""

if not st.session_state.get("visitor_id"):
    _visitor = st.components.v2.component("diyrag_visitor_id", js=_VISITOR_JS)
    _result = _visitor(key="diyrag_visitor", on_visitor_change=lambda: None, height=0)
    if getattr(_result, "visitor", None):
        st.session_state.visitor_id = str(_result.visitor)[:64]

CLIENT_ID = f"visitor:{st.session_state.visitor_id}" if st.session_state.get("visitor_id") else f"session:{SESSION_ID}"
HEADERS = {"X-Session-Id": SESSION_ID, "X-Client-Id": CLIENT_ID}
if APP_TOKEN:
    HEADERS["X-App-Token"] = APP_TOKEN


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

if st.session_state.get("quota_for") != CLIENT_ID:
    st.session_state.setdefault("quota", None)
    try:
        response = requests.get(f"{API_BASE_URL}/quota", headers=HEADERS, timeout=25)
        if response.ok:
            st.session_state.quota = response.json()
            st.session_state.quota_for = CLIENT_ID
    except (requests.RequestException, ValueError):
        pass

if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


def out_of_questions() -> bool:
    quota = st.session_state.quota or {}
    return quota.get("limit", 0) > 0 and quota.get("remaining") == 0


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
        yield f"{ERROR_MARK} Can't reach the backend right now. Please try again in a moment."
        return

    if response.status_code == 429 and st.session_state.quota:
        st.session_state.quota["remaining"] = 0
    if response.status_code != 200:
        yield f"{ERROR_MARK} {error_detail(response)}"
        return

    remaining = response.headers.get("X-Questions-Remaining", "")
    if st.session_state.quota and remaining.lstrip("-").isdigit():
        st.session_state.quota["remaining"] = int(remaining)

    response.encoding = "utf-8"
    for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
        if chunk:
            yield chunk


with st.sidebar:
    st.subheader("Document")
    if st.session_state.ingested:
        st.write(st.session_state.document_name or "Your previous document")
        if st.button("Replace / remove document", icon=":material/swap_horiz:"):
            clear_all()
            st.rerun()
        if st.session_state.chat_history and st.button("Clear chat", icon=":material/delete:"):
            st.session_state.chat_history = []
            st.rerun()
    else:
        st.caption("No document yet.")
    st.caption(f"Max {MAX_UPLOAD_MB} MB per PDF. Documents are deleted automatically after 24 hours.")

    quota = st.session_state.quota
    if quota and quota.get("limit", 0) > 0:
        st.divider()
        left, limit = quota.get("remaining", 0), quota["limit"]
        st.progress(left / limit, text=f"Questions left today: **{left} / {limit}**")
        st.caption("Each visitor gets a few free questions a day.")


if not st.session_state.ingested:
    st.write("Upload a PDF, then ask anything about what's inside.")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file is not None:
        size_mb = uploaded_file.size / (1024 * 1024)
        too_big = size_mb > MAX_UPLOAD_MB
        if too_big:
            st.error(f"This file is {size_mb:.1f} MB, the limit is {MAX_UPLOAD_MB} MB.")
        else:
            st.pdf(uploaded_file)

        if st.button("Process document", disabled=too_big, type="primary", icon=":material/upload:"):
            file_bytes = uploaded_file.getvalue()
            files = {"file": (uploaded_file.name, file_bytes, "application/pdf")}

            with st.spinner("Reading and indexing the document..."):
                try:
                    response = requests.post(
                        f"{API_BASE_URL}/documents", files=files, headers=HEADERS, timeout=180
                    )
                except requests.RequestException:
                    st.error("Can't reach the backend right now. Please try again in a moment.")
                    response = None

            if response is not None:
                if response.status_code == 200:
                    data = response.json()
                    st.session_state.ingested = True
                    st.session_state.document_name = uploaded_file.name
                    st.session_state.pdf_bytes = file_bytes
                    st.session_state.chat_history = []
                    pages = data.get("pages", "?")
                    st.session_state.flash = (
                        f"Ready: {pages} page{'s' if pages != 1 else ''}, {data['chunks_indexed']} text chunks indexed."
                    )
                    st.rerun()
                else:
                    st.error(f"Couldn't process the document: {error_detail(response)}")
else:
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))

    if st.session_state.pdf_bytes:
        with st.expander("Show PDF", expanded=False):
            st.pdf(st.session_state.pdf_bytes)

    st.subheader("Ask your document")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if out_of_questions():
        st.info("You've used all your free questions for today. Come back tomorrow!", icon=":material/hourglass_empty:")

    user_input = st.chat_input("Ask something about your document...", disabled=out_of_questions())
    if user_input and not out_of_questions():
        history = list(st.session_state.chat_history)

        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            answer = st.write_stream(stream_chat_response(user_input, history))

        # Errors are shown but never stored, so they do not poison the next request's context.
        if not str(answer).startswith(ERROR_MARK):
            st.session_state.chat_history.append({"role": "user", "content": user_input})
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
        st.rerun()
