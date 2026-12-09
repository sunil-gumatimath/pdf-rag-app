import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from config import ensure_ui_runtime_ready, safe_upload_path, sanitize_upload_filename
from custom_types import QueryPDFEventData

load_dotenv()
# UI-only settings: no GOOGLE_API_KEY / Qdrant credentials in this process.
settings = ensure_ui_runtime_ready()
logger = logging.getLogger("streamlit_app")

REQUEST_TIMEOUT_SECONDS = 5.0
RUN_OUTPUT_TIMEOUT_SECONDS = 120.0
INGEST_RUN_TIMEOUT_SECONDS = 600.0
RUN_OUTPUT_POLL_INTERVAL_SECONDS = 0.5


st.set_page_config(page_title="RAG Ingest PDF", page_icon="📄", layout="centered")


def _event_api_origin() -> str:
    env_base = os.environ.get("INNGEST_BASE_URL", "").strip()
    if env_base:
        return env_base.rstrip("/")
    if settings.inngest_is_production:
        return "https://inn.gs"
    return settings.inngest_api_base.rstrip("/").removesuffix("/v1").rstrip("/")


def _send_event(name: str, data: dict) -> str:
    # Direct POST to the event intake endpoint. The locked inngest SDK's
    # send() fails to parse responses from current dev servers, while a
    # plain POST to /e/<key> returns the event ids as JSON.
    event_key = settings.inngest_event_key or "NO_EVENT_KEY_SET"
    url = f"{_event_api_origin()}/e/{event_key}"
    headers = {"Content-Type": "application/json"}
    if settings.inngest_event_key:
        headers["Authorization"] = f"Bearer {settings.inngest_event_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps([{"name": name, "data": data}]).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    # HTTPError propagates on purpose: the upload flow distinguishes a
    # definite rejection (4xx) from ambiguous failures (timeout, 5xx),
    # where intake may already have accepted the event.
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    ids = payload.get("ids") if isinstance(payload, dict) else None
    if not ids:
        raise RuntimeError("Inngest did not return an event id.")
    return str(ids[0])


def _is_pdf_bytes(file_bytes: bytes) -> bool:
    return b"%PDF-" in file_bytes[:1024]


def save_uploaded_pdf(file) -> tuple[Path, str]:
    safe_name = sanitize_upload_filename(file.name)
    file_bytes = bytes(file.getbuffer())

    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    if len(file_bytes) > settings.max_pdf_file_bytes:
        max_mb = settings.max_pdf_file_bytes // (1024 * 1024)
        raise ValueError(f"Uploaded file exceeds the {max_mb} MB limit.")

    if not _is_pdf_bytes(file_bytes):
        raise ValueError("Uploaded file is not a valid PDF.")

    # Keep uuid + filename within the event model's 255-char pdf_path limit.
    ext = safe_name[-4:]
    stem = safe_name[:-4][:218]
    unique_name = f"{uuid.uuid4().hex}_{stem}{ext}"
    file_path = safe_upload_path(unique_name, settings.uploads_dir)
    file_path.write_bytes(file_bytes)
    return file_path, safe_name


def resolve_ingest_target(
    uploaded, failed_detail: tuple[Path, str] | None
) -> tuple[Path, str]:
    """Reuse the file the worker kept after a failed run, if it still exists.

    Retry previously saved a second copy and orphaned the first in
    uploads/ forever. A kept file that the worker has since deleted
    (ingest actually succeeded after our timeout) falls back to saving
    a fresh copy; re-ingesting is idempotent by deterministic ids.
    """
    if failed_detail is not None:
        path, source_name = failed_detail
        if Path(path).exists():
            return Path(path), source_name
    return save_uploaded_pdf(uploaded)


def send_rag_ingest_event(pdf_path: Path, source_name: str) -> str:
    return _send_event(
        "rag/ingest_pdf",
        {"pdf_path": pdf_path.name, "source_id": source_name},
    )


def _api_base() -> str:
    return os.environ.get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def _documents_headers() -> dict:
    if settings.documents_token:
        return {"Authorization": f"Bearer {settings.documents_token}"}
    return {}


def _inngest_api_base() -> str:
    return settings.inngest_api_base.rstrip("/")


def fetch_runs(event_id: str) -> list[dict]:
    url = f"{_inngest_api_base()}/events/{event_id}/runs"
    headers = {}
    if settings.inngest_is_production and settings.inngest_signing_key:
        headers["Authorization"] = f"Bearer {settings.inngest_signing_key}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        data = json.loads(response.read().decode("utf-8"))
    runs = data.get("data", [])
    return runs if isinstance(runs, list) else []


def wait_for_run_output(
    event_id: str,
    timeout_s: float = RUN_OUTPUT_TIMEOUT_SECONDS,
    poll_interval_s: float = RUN_OUTPUT_POLL_INTERVAL_SECONDS,
) -> dict:
    start = time.time()
    last_status = None

    while True:
        runs = fetch_runs(event_id)
        if runs:
            run = runs[0]
            status = run.get("status")
            last_status = status or last_status

            if status in ("Completed", "Succeeded", "Success", "Finished"):
                output = run.get("output")
                return output if isinstance(output, dict) else {}

            if status in ("Failed", "Cancelled", "Skipped", "Overflowed"):
                raise RuntimeError(f"Function run {status}")

        if time.time() - start > timeout_s:
            raise TimeoutError(
                f"Timed out waiting for run output (last status: {last_status})"
            )

        time.sleep(poll_interval_s)


st.title("Upload a PDF to Ingest")
uploaded = st.file_uploader("Choose a PDF", type=["pdf"], accept_multiple_files=False)

if uploaded is not None:
    # Streamlit re-runs this script on every interaction; only ingest once
    # per uploaded file in this session.
    upload_key = str(
        getattr(uploaded, "file_id", f"{uploaded.name}:{uploaded.size}")
    )
    if "processed_uploads" not in st.session_state:
        st.session_state["processed_uploads"] = set()
    if "failed_uploads" not in st.session_state:
        st.session_state["failed_uploads"] = set()
    if "failed_upload_details" not in st.session_state:
        st.session_state["failed_upload_details"] = {}
    processed_uploads = st.session_state["processed_uploads"]
    failed_uploads = st.session_state["failed_uploads"]
    failed_details = st.session_state["failed_upload_details"]
    if upload_key in failed_uploads:
        st.error("Ingestion of this file failed earlier in this session.")
        if st.button("Retry ingestion", key=f"retry_{upload_key}"):
            failed_uploads.discard(upload_key)
            st.rerun()
    elif upload_key in processed_uploads:
        st.caption("This file was already ingested in this session.")
    else:
        path = None
        source_name = ""
        try:
            with st.spinner("Uploading and triggering ingestion..."):
                path, source_name = resolve_ingest_target(
                    uploaded, failed_details.get(upload_key)
                )
                try:
                    event_id = send_rag_ingest_event(path, source_name)
                except urllib.error.HTTPError as exc:
                    # A 4xx means intake definitely rejected the event, so the
                    # worker will never read this file: safe to clean up.
                    # Anything else (timeout, connection error, 5xx) is
                    # ambiguous - intake may already have accepted the event,
                    # so retain the PDF for the worker instead of deleting it.
                    if 400 <= exc.code < 500:
                        path.unlink(missing_ok=True)
                    raise
                wait_for_run_output(
                    event_id, timeout_s=INGEST_RUN_TIMEOUT_SECONDS
                )
            processed_uploads.add(upload_key)
            failed_details.pop(upload_key, None)
            st.success(f"Ingested: {source_name}")
            st.caption("You can upload another PDF if you like.")
        except Exception as exc:
            failed_uploads.add(upload_key)
            if path is not None:
                # Keep the exact file for Retry instead of re-saving a copy.
                failed_details[upload_key] = (path, source_name)
            logger.exception("Ingestion failed")
            st.error(
                str(exc)
                if isinstance(exc, ValueError)
                else "Ingestion failed. See the terminal log for details."
            )

st.divider()
st.subheader("Your documents")
try:
    list_request = urllib.request.Request(
        f"{_api_base()}/documents", headers=_documents_headers()
    )
    with urllib.request.urlopen(
        list_request, timeout=REQUEST_TIMEOUT_SECONDS
    ) as response:
        documents = json.loads(response.read().decode("utf-8")).get("documents", [])
except Exception:
    documents = []
    st.caption("Document list unavailable (is the API running?)")

if documents:
    for doc in documents:
        col1, col2 = st.columns([3, 1])
        col1.write(f"{doc['source']} - {doc['chunks']} chunks")
        if col2.button("Delete", key=f"delete_{doc['source']}"):
            try:
                quoted = urllib.parse.quote(doc["source"], safe="")
                request = urllib.request.Request(
                    f"{_api_base()}/documents/{quoted}",
                    method="DELETE",
                    headers=_documents_headers(),
                )
                with urllib.request.urlopen(request, timeout=30) as del_response:
                    del_response.read()
                st.rerun()
            except Exception:
                logger.exception("Delete document failed")
                st.error("Delete failed. See the terminal log for details.")
else:
    st.caption("No documents ingested yet.")

st.divider()
st.title("Ask a question about your PDFs")


def send_rag_query_event(question: str, top_k: int) -> str:
    payload = QueryPDFEventData(
        question=question[: settings.max_question_chars],
        top_k=min(top_k, settings.max_top_k),
    )
    return _send_event("rag/query_pdf_ai", payload.model_dump())


with st.form("rag_query_form"):
    question = st.text_input(
        "Your question",
        max_chars=settings.max_question_chars,
        help=f"Maximum {settings.max_question_chars} characters.",
    )
    top_k = st.number_input(
        "How many chunks to retrieve",
        min_value=1,
        max_value=settings.max_top_k,
        value=min(5, settings.max_top_k),
        step=1,
    )
    submitted = st.form_submit_button("Ask")

    if submitted:
        try:
            payload = QueryPDFEventData(question=question, top_k=int(top_k))
            with st.spinner("Sending event and generating answer..."):
                event_id = send_rag_query_event(payload.question, payload.top_k)
                output = wait_for_run_output(event_id)
                answer = str(output.get("answer", "")).strip()
                sources = output.get("sources", [])

            st.subheader("Answer")
            st.write(answer or "(No answer)")
            if isinstance(sources, list) and sources:
                st.caption("Sources")
                for source in sources:
                    st.write(f"- {source}")
        except Exception as exc:
            logger.exception("Query failed")
            st.error(
                str(exc)
                if isinstance(exc, ValueError)
                else "Query failed. See the terminal log for details."
            )
