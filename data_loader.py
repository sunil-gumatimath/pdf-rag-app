from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from google import genai
from google.genai import types
from llama_index.core.node_parser import SentenceSplitter
from pypdf import PdfReader

from config import get_settings

_PDF_MAGIC = b"%PDF-"


@lru_cache(maxsize=1)
def get_gemini_client() -> genai.Client:
    settings = get_settings()
    return genai.Client(api_key=settings.google_api_key)


def _get_splitter() -> SentenceSplitter:
    return SentenceSplitter(chunk_size=1000, chunk_overlap=150)


def _validate_pdf_path(path: str | Path) -> Path:
    settings = get_settings()
    pdf_path = Path(path).resolve()

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")

    if not pdf_path.is_file():
        raise ValueError(f"PDF path must point to a file: {pdf_path}")

    try:
        pdf_path.relative_to(settings.uploads_dir)
    except ValueError as exc:
        raise ValueError(
            f"PDF path must stay within the uploads directory: {pdf_path}"
        ) from exc

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only .pdf files are allowed.")

    if pdf_path.stat().st_size > settings.max_pdf_file_bytes:
        raise ValueError(
            f"PDF file exceeds the maximum allowed size of "
            f"{settings.max_pdf_file_bytes} bytes."
        )

    with pdf_path.open("rb") as handle:
        # Positions are where %PDF- starts; tolerate a junk prefix the way
        # PDF readers do (search the first 1024 bytes, not just offset 0).
        header = handle.read(1024)

    if _PDF_MAGIC not in header:
        raise ValueError("Uploaded file is not a valid PDF.")

    return pdf_path


def load_and_chunk_pdf(path: str | Path) -> list[tuple[str, int]]:
    pdf_path = _validate_pdf_path(path)
    settings = get_settings()
    reader = PdfReader(str(pdf_path))
    splitter = _get_splitter()

    chunks: list[tuple[str, int]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        # Fail fast on oversized documents, before paying to embed them.
        if page_number > settings.max_pdf_pages:
            raise ValueError(
                f"PDF exceeds the maximum allowed page count of "
                f"{settings.max_pdf_pages} pages."
            )
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for chunk in splitter.split_text(text):
            cleaned = chunk.strip()
            if cleaned:
                chunks.append((cleaned, page_number))
                if len(chunks) > settings.max_chunks_per_pdf:
                    raise ValueError(
                        f"PDF exceeds the maximum allowed chunk count of "
                        f"{settings.max_chunks_per_pdf} chunks."
                    )

    if not chunks:
        raise ValueError(f"No extractable text was found in PDF: {pdf_path.name}")

    return chunks


def embed_texts(
    texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT"
) -> list[list[float]]:
    # Reject instead of dropping: silently filtering would misalign
    # vectors with their source texts for any caller that zips them.
    if not texts or any(
        not isinstance(text, str) or not text.strip() for text in texts
    ):
        raise ValueError("Every text input for embedding must be a non-empty string.")
    cleaned_texts = [text.strip() for text in texts]

    settings = get_settings()
    client = get_gemini_client()
    embeddings: list[list[float]] = []

    # Batch 100 at a time: far fewer round-trips than one call per chunk.
    for start in range(0, len(cleaned_texts), 100):
        batch = cleaned_texts[start : start + 100]
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=batch,
            config=types.EmbedContentConfig(
                output_dimensionality=settings.embedding_dim,
                task_type=task_type,
            ),
        )

        if not response.embeddings or len(response.embeddings) != len(batch):
            raise ValueError("Embedding response did not contain one vector per text.")

        for embedding in response.embeddings:
            values = embedding.values
            if values is None:
                raise ValueError("Embedding response contained empty vector values.")

            vector = list(values)
            if len(vector) != settings.embedding_dim:
                raise ValueError(
                    f"Unexpected embedding dimension: got {len(vector)}, "
                    f"expected {settings.embedding_dim}."
                )

            embeddings.append(vector)

    return embeddings
