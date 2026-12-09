# PDF RAG Application

A Retrieval-Augmented Generation (RAG) application that ingests PDF documents, chunks and embeds them with Google Gemini, stores vectors in Qdrant, and exposes event-driven workflows through FastAPI + Inngest with a Streamlit UI.

## Overview

This project lets you:

- upload PDF files from a Streamlit interface
- trigger ingestion through Inngest
- extract PDF text with pypdf and chunk it with LlamaIndex's SentenceSplitter
- generate embeddings with Google Gemini
- store vectors in Qdrant
- ask questions against the uploaded documents

## Architecture

```/dev/null/architecture.txt#L1-16
PDF upload
   |
   v
Streamlit UI
   |
   v
Inngest event
   |
   v
FastAPI + Inngest handler
   |
   v
pypdf + SentenceSplitter
   |
   v
Google Gemini embeddings
   |
   v
Qdrant vector store
   |
   v
Gemini answer generation
```

## Project Structure

```/dev/null/project-structure.txt#L1-14
pdf-rag-application/
├── main.py
├── data_loader.py
├── vector_db.py
├── custom_types.py
├── config.py
├── rate_limit.py
├── streamlit_app.py
├── tests/
├── pyproject.toml
├── uv.lock
├── .env.example
├── .gitignore
├── README.md
├── qdrant_storage/
└── uploads/
```

## Tech Stack

- FastAPI
- Inngest
- Streamlit
- Google Gemini
- Qdrant
- LlamaIndex (text splitting)
- pypdf (PDF text extraction)
- Pydantic
- python-dotenv
- uv

## Security Notes

This project includes several security-focused protections:

- environment-driven runtime configuration
- startup validation for required environment variables
- safer upload handling with filename sanitization
- upload path restriction to a project-controlled directory
- PDF header and file-size checks
- query length and retrieval-count limits
- localhost-only validation for the Inngest API base in dev mode (cloud URLs allowed in production)
- `/documents` list/delete restricted to localhost/Docker-bridge callers in every mode, plus a `DOCUMENTS_TOKEN` bearer token (required in production mode, so a TLS proxy that makes every caller look like localhost still cannot delete documents unauthenticated)
- published Docker ports bound to 127.0.0.1 in Compose and in the manual commands below
- strict boolean parsing: an invalid INNGEST_IS_PRODUCTION value fails startup instead of silently disabling production mode
- request throttling with a persistent local SQLite-backed counter, per caller IP on `/api/inngest` and `/documents` (behind a proxy, all clients share the proxy's bucket; the in-process lock means the limit is per API process). The limiter runs off the event loop and fails closed with 503 if its database errors. Signed Inngest webhook POSTs in production are exempt — the SDK verifies their signature, and every invocation would otherwise share one bucket behind Inngest's/proxy IPs
- optional Qdrant API key support
- reduced prompt-injection risk through context limiting and stricter model instructions

Keep in mind:

- prompt injection in RAG systems can be reduced, but never fully eliminated
- local development defaults are not a substitute for production network security
- uploaded PDFs should still be treated as untrusted content
- this is a single-user design: one global Qdrant collection, documents identified by file name (re-uploading the same name replaces it), and every query searches every document. Do not expose one deployment to multiple users without adding per-user isolation and authentication first

## Prerequisites

- Python 3.14+
- [uv](https://github.com/astral-sh/uv)
- [Docker](https://www.docker.com/)
- a Google AI API key
- optional: Inngest signing key for production
- optional: Qdrant API key if you secure your Qdrant instance

## Local Setup

### 1. Clone the repository

```/dev/null/setup.sh#L1-2
git clone https://github.com/sunil-gumatimath/pdf-rag-app.git
cd pdf-rag-app
```

### 2. Install dependencies

```/dev/null/setup.sh#L4-4
uv sync
```

### 3. Create `.env`

Copy the example file:

```/dev/null/env-copy.ps1#L1-2
Copy-Item .env.example .env
# or in CMD: copy .env.example .env
```

Then update it with your local values.

### 4. Minimum local `.env`

```/dev/null/example.env#L1-11
GOOGLE_API_KEY=your_google_api_key_here
LLM_MODEL=gemini-3.6-flash
EMBED_MODEL=gemini-embedding-001
QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION=docs
INNGEST_APP_ID=rag_app
INNGEST_IS_PRODUCTION=false
INNGEST_API_BASE=http://127.0.0.1:8288/v1
MAX_PDF_FILE_BYTES=26214400
RATE_LIMIT_PER_MINUTE=30
UPLOADS_DIR=uploads
```

### 5. Start Qdrant

#### PowerShell

```/dev/null/qdrant-powershell.ps1#L1-7
docker run -d `
  --name qdrant `
  -p 127.0.0.1:6333:6333 `
  -v "${PWD}/qdrant_storage:/qdrant/storage" `
  qdrant/qdrant:v1.20.3
```

#### CMD

```/dev/null/qdrant-cmd.bat#L1-1
docker run -d --name qdrant -p 127.0.0.1:6333:6333 -v "%cd%/qdrant_storage:/qdrant/storage" qdrant/qdrant:v1.20.3
```

#### Optional: secure Qdrant with an API key

```/dev/null/qdrant-secure.ps1#L1-8
docker run -d `
  --name qdrant `
  -p 127.0.0.1:6333:6333 `
  -e QDRANT__SERVICE__API_KEY=your_qdrant_api_key `
  -v "${PWD}/qdrant_storage:/qdrant/storage" `
  qdrant/qdrant:v1.20.3
```

If you enable a Qdrant API key, also set `QDRANT_API_KEY` in `.env`.

## Run Order

Start the app in this order.

### Terminal 1: FastAPI app

```/dev/null/run-api.sh#L1-1
uv run uvicorn main:app --reload
```

Runs on:

- `http://127.0.0.1:8000`

### Terminal 2: Inngest dev server

```/dev/null/run-inngest.sh#L1-1
npx inngest-cli@latest dev -u http://127.0.0.1:8000/api/inngest --no-discovery
```

### Terminal 3: Streamlit UI

```/dev/null/run-streamlit.sh#L1-1
uv run streamlit run .\streamlit_app.py
```

Runs on:

- `http://127.0.0.1:8501`

## Usage Flow

### Upload a PDF

The Streamlit UI will:

1. save the file into the configured uploads directory
2. validate the file name, extension, size, and PDF header
3. trigger an Inngest ingestion event and wait for the run to finish (up to 10 minutes for large files)
4. extract and chunk the document
5. embed chunks with Gemini (in batches; documents over `MAX_PDF_PAGES` or `MAX_CHUNKS_PER_PDF` are rejected before any embedding is paid for)
6. store vectors in Qdrant in batches, replacing any previous version stored under the same file name
7. show success only after ingestion completes; on failure the UI reports the error and the worker keeps the file in uploads/ for a retry

The UI ingests each selected file once per session. If ingestion fails, use the Retry ingestion button instead of re-selecting the file — failed uploads are not resent automatically on page interactions. To replace a document, upload a changed copy under the same file name.

### Ask a Question

The query flow will:

1. send a query event
2. validate question length and `top_k`
3. embed the user question
4. search matching chunks in Qdrant
5. send the retrieved context to Gemini
6. return an answer with sources (file name and page where available)

## Documents

The API lists ingested documents at `GET /documents` (source file name and chunk count per document) and deletes one with `DELETE /documents/{source}`, which removes its chunks from Qdrant. The Streamlit UI shows the same list under "Your documents" with a Delete button per file. Both endpoints only accept localhost/Docker-bridge callers, in every mode, and require the `DOCUMENTS_TOKEN` bearer token when one is configured (mandatory in production mode). Keep the API bound to loopback (as Compose does) or behind equivalent protections.

## Event Models

### Ingest Event

```/dev/null/ingest-event.json#L1-6
{
  "name": "rag/ingest_pdf",
  "data": {
    "pdf_path": "document.pdf",
    "source_id": "document.pdf"
  }
}
```

### Query Event

```/dev/null/query-event.json#L1-6
{
  "name": "rag/query_pdf_ai",
  "data": {
    "question": "Summarize the uploaded report",
    "top_k": 5
  }
}
```

## Configuration Reference

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_API_KEY` | Yes | Google AI API key used for embeddings and generation |
| `INNGEST_APP_ID` | No | Inngest app identifier |
| `INNGEST_IS_PRODUCTION` | No | Enables production behavior for Inngest. Must be a recognized boolean (1/0, true/false, yes/no, on/off); invalid values fail startup |
| `INNGEST_SIGNING_KEY` | Production only | Required when production mode is enabled |
| `INNGEST_EVENT_KEY` | Production only | Event key the Streamlit UI sends events with; required when `INNGEST_IS_PRODUCTION=true` |
| `DOCUMENTS_TOKEN` | Production only | Bearer token required on `GET`/`DELETE /documents`; required when `INNGEST_IS_PRODUCTION=true`. The UI sends it automatically from the same `.env` |
| `INNGEST_API_BASE` | No | Inngest API base polled by Streamlit for run output. Localhost-only in dev mode; Inngest Cloud URLs are allowed when `INNGEST_IS_PRODUCTION=true` |
| `INNGEST_BASE_URL` | No | Event intake base URL Streamlit posts events to. When unset, the UI derives it from `INNGEST_API_BASE` in dev mode and uses `https://inn.gs` in production |
| `QDRANT_URL` | No | Qdrant base URL |
| `QDRANT_API_KEY` | No | API key for secured Qdrant deployments |
| `QDRANT_COLLECTION` | No | Qdrant collection name |
| `EMBED_MODEL` | No | Embedding model name |
| `EMBED_DIM` | No | Embedding vector size, sent to Gemini as `output_dimensionality` (128-3072; Google recommends 768, 1536, or 3072). Must match the Qdrant collection's vector size |
| `LLM_MODEL` | No | Gemini model used for answer generation (default `gemini-3.6-flash`, a stable model — pin a stable name in production) |
| `MAX_PDF_FILE_BYTES` | No | Maximum allowed upload size in bytes. A legacy `MAX_PDF_FILE_MB` is also accepted; `MAX_PDF_FILE_BYTES` takes precedence when both are set |
| `MAX_PDF_PAGES` | No | Maximum pages per PDF; larger documents are rejected before embedding |
| `MAX_CHUNKS_PER_PDF` | No | Maximum chunks per PDF; larger documents are rejected before embedding |
| `MAX_QUESTION_CHARS` | No | Maximum question length; longer questions are truncated |
| `MAX_CONTEXT_CHARS` | No | Maximum context length passed to the model |
| `MAX_TOP_K` | No | Maximum retrieval count; larger requests are clamped to this value |
| `SEARCH_SCORE_THRESHOLD` | No | Minimum cosine similarity for retrieved chunks, from 0 (default, no filtering) to just under 1 |
| `RATE_LIMIT_PER_MINUTE` | No | Request throttle limit per minute |
| `RATE_LIMIT_WINDOW_SECONDS` | No | Size of the throttle time window |
| `RATE_LIMIT_DB_PATH` | No | Path to the persistent throttle SQLite database |
| `UPLOADS_DIR` | No | Directory used for uploaded PDFs. In Compose, both services force `/app/uploads` so the UI and API share the uploads volume |

## Ignored Files and Local-Only Data

The following should stay out of version control:

- `.env`
- `.venv/`
- `uploads/`
- `qdrant_storage/`
- local throttle database files such as `.rate_limit.sqlite3`, `*.sqlite3`, and `*.db`
- IDE-specific folders like `.vscode/` and `.idea/`

Files you should commit:

- `uv.lock`
- `.env.example`
- source files
- `README.md`

## Production Notes

Before deploying to production:

- set `INNGEST_IS_PRODUCTION=true`
- set a valid `INNGEST_SIGNING_KEY`, `INNGEST_EVENT_KEY`, and `DOCUMENTS_TOKEN` (startup fails without each of them)
- note that `docker-compose.yml` is a local development stack (Inngest dev server). To secure its Qdrant, add `QDRANT__SERVICE__API_KEY` to the `qdrant` service environment and set `QDRANT_API_KEY` in `.env` to the same value
- after upgrading the Docker image (containers now run as uid 10001), an existing `uploads` volume may need a one-time `chown`: `docker run --rm -v pdf-rag_uploads:/app/uploads alpine chown -R 10001:10001 /app/uploads`
- put the FastAPI app behind TLS
- restrict public access with network-level protections
- secure Qdrant with an API key if it is exposed outside localhost
- keep `.env` out of version control
- review upload size and throttle settings for your workload
- rotate API keys immediately if they are ever exposed
- Compose and the Dockerfile pin image versions (Qdrant v1.20.3, Inngest v1.53.0, uv 0.9.25). Bump pins deliberately and re-test ingestion and question polling after upgrades
- point health checks at `GET /health`; it returns 503 when Qdrant is unreachable

## Tests

Run the unit tests from the repo root after `uv sync`:

```bash
uv run python -m unittest discover -s tests -t . -v
```

`tests/test_core.py` covers settings validation (including production requirements, embedding-dimension range, PDF caps, and UI settings without a Google key), event models, filename sanitization, and the rate limiter. `tests/test_services.py` covers embedding configuration, batching, and strict input validation, PDF page/chunk caps and text extraction (including junk-prefixed files), Qdrant replacement ordering, concurrency, batched upsert, payload indexing, dimension checks, search threshold and page labels, facet-based document listing, the `/documents` token/IP middleware and rate-limit paths, `/health`, Streamlit upload validation, retry-file reuse, run-status handling, and context truncation. The service tests use the real `llama_index` and `qdrant_client` packages when they import cleanly, and install minimal stand-ins for those imports when they do not.

## Troubleshooting

### Missing environment variable errors

Make sure `.env` exists and includes at least:

```/dev/null/min-env.env#L1-2
GOOGLE_API_KEY=your_google_ai_api_key_here
QDRANT_URL=http://127.0.0.1:6333
```

### Streamlit not starting

Usually this means one of the following:

- `.env` is missing
- `GOOGLE_API_KEY` is missing
- `.env` was saved with the wrong variable name such as `GEMINI_API_KEY`
- the file is named `.env.txt` instead of `.env`

### Qdrant connection issues

- ensure Docker is running
- ensure Qdrant is listening on port `6333`
- verify `QDRANT_URL`
- if API key auth is enabled, verify `QDRANT_API_KEY`

### Inngest run output not appearing

- ensure the FastAPI app is running on port `8000`
- ensure the Inngest dev server is running
- ensure `INNGEST_API_BASE` points to `http://127.0.0.1:8288/v1` for local development
- in production, run polling authenticates with `INNGEST_SIGNING_KEY` as a Bearer token; use a reachable base such as `https://api.inngest.com/v1` for Inngest Cloud (inside Compose the UI uses `http://inngest:8288/v1`)

### Upload issues

- confirm the uploaded file is a real PDF
- "No extractable text was found in PDF" means the PDF is scanned/images-only (or encrypted): there is no OCR, so run it through an OCR tool first
- check the file size against `MAX_PDF_FILE_BYTES`, and page/chunk counts against `MAX_PDF_PAGES` / `MAX_CHUNKS_PER_PDF`
- ensure the uploads directory is writable
- large files can take several minutes to ingest; the UI waits up to 10 minutes and reports failure instead of success if the run fails — check the FastAPI and Inngest logs, then use the Retry ingestion button in the UI (failed uploads are not resent automatically on page interactions)
- on a definite intake rejection (HTTP 4xx) the saved copy is cleaned up; on timeouts or ambiguous errors it is kept in `uploads/`, because the event may already have been accepted

### Embedding dimension mismatch

- `Unexpected embedding dimension` means the model returned a different size than `EMBED_DIM`. Set `EMBED_DIM` to a supported output size (768, 1536, or the 3072 default)
- `Qdrant collection ... has vector size X, but EMBED_DIM is Y` means the existing collection was created at a different size. Either set `EMBED_DIM` back to X or recreate the collection (clear the Qdrant volume), then re-upload your PDFs

### Invalid boolean environment variable

- `INNGEST_IS_PRODUCTION` must be one of `1`/`0`, `true`/`false`, `yes`/`no`, or `on`/`off`. Any other value fails startup on purpose, so a typo cannot silently disable production protections

### Throttling behavior

- check `RATE_LIMIT_PER_MINUTE`
- verify the configured `RATE_LIMIT_DB_PATH` is writable
- remove the throttle database only when you intentionally want to reset local counters

## License

This project is intended for educational and personal use.