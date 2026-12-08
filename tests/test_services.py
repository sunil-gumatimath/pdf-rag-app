"""Tests for modules needing heavy deps (llama_index, qdrant_client).

In the project's locked environment (uv/Docker) the real packages import
fine. On machines where those native deps cannot load, minimal stand-ins
are installed for the import-time names only, so the logic under test
(delete ordering, embed config, truncation, PDF text extraction via
pypdf) still runs. Stand-ins are never used when real imports succeed.
"""

import os
import sys
import threading
import time
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch


def _stub(name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


class _StubSplitter:
    def __init__(self, chunk_size=1000, chunk_overlap=0):
        self.chunk_size = chunk_size

    def split_text(self, text):
        return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]


class _StubModel:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _StubVectorParams:
    def __init__(self, size=None, distance=None):
        self.size = size
        self.distance = distance


class _StubDistance:
    COSINE = "Cosine"


def _install_stubs():
    _stub("llama_index")
    _stub("llama_index.core")
    _stub("llama_index.core.node_parser", SentenceSplitter=_StubSplitter)
    _stub("qdrant_client", QdrantClient=object)
    _stub(
        "qdrant_client.models",
        Distance=_StubDistance,
        PayloadSchemaType=SimpleNamespace(KEYWORD="keyword"),
        PointIdsList=_StubModel,
        FieldCondition=_StubModel,
        Filter=_StubModel,
        FilterSelector=_StubModel,
        MatchValue=_StubModel,
        PointStruct=_StubModel,
        VectorParams=_StubVectorParams,
    )


try:
    import data_loader
    import vector_db
except ImportError:
    _install_stubs()
    import data_loader
    import vector_db

import config
from vector_db import QdrantStorage


class FakeQdrantClient:
    def __init__(self, exists, size, payload_schema=None, search_points=None, scroll_points=None):
        self.exists = exists
        self.size = size
        self.deleted = False
        self.created = False
        self.payload_schema = payload_schema or {}
        self.search_points = search_points or []
        self.scroll_points = scroll_points or []
        self.indexes = []
        self.query_kwargs = {}
        self.ops = []
        self.block_first_upsert = False
        self.fail_upsert = False
        self.deleted_selector = None
        self._upsert_blocked_once = False
        self.upsert_entered = threading.Event()
        self.release_upserts = threading.Event()

    def collection_exists(self, name):
        return self.exists

    def get_collection(self, name):
        vectors = SimpleNamespace(size=self.size)
        params = SimpleNamespace(vectors=vectors)
        return SimpleNamespace(
            config=SimpleNamespace(params=params), payload_schema=self.payload_schema
        )

    def create_collection(self, collection_name, vectors_config):
        self.created = True
        self.exists = True
        self.size = vectors_config.size
        self.payload_schema = {}

    def create_payload_index(self, collection_name=None, field_name=None, field_schema=None, **kw):
        self.indexes.append((collection_name, field_name, field_schema))
        self.payload_schema[field_name] = object()

    def delete(self, collection_name=None, points_selector=None, **kw):
        self.deleted = True
        self.deleted_selector = points_selector
        self.ops.append("delete")

    def upsert(self, collection_name=None, points=None, **kw):
        self.ops.append("upsert-start")
        if self.fail_upsert:
            raise RuntimeError("upsert boom")
        if self.block_first_upsert and not self._upsert_blocked_once:
            self._upsert_blocked_once = True
            self.upsert_entered.set()
            self.release_upserts.wait(timeout=10)
        self.ops.append("upsert-end")

    def query_points(self, collection_name=None, query=None, limit=None, **kw):
        self.query_kwargs = {"limit": limit, **kw}
        return SimpleNamespace(points=self.search_points)

    def scroll(self, collection_name=None, limit=10, offset=None, **kw):
        start = offset or 0
        batch = self.scroll_points[start : start + limit]
        next_offset = start + limit if start + limit < len(self.scroll_points) else None
        return batch, next_offset


def make_storage(client, dim=768):
    storage = QdrantStorage.__new__(QdrantStorage)
    storage.collection = "docs"
    storage.dim = dim
    storage.client = client
    return storage


class DeleteBySourceTests(unittest.TestCase):
    def test_dimension_mismatch_raises_before_any_delete(self):
        client = FakeQdrantClient(exists=True, size=3072)
        storage = make_storage(client, dim=768)
        with self.assertRaises(ValueError):
            storage.delete_by_source("doc.pdf")
        self.assertFalse(client.deleted)

    def test_missing_collection_is_created_then_delete_runs(self):
        client = FakeQdrantClient(exists=False, size=None)
        storage = make_storage(client)
        storage.delete_by_source("doc.pdf")
        self.assertTrue(client.created)
        self.assertTrue(client.deleted)


class ReplaceBySourceTests(unittest.TestCase):
    def _blocking_storage(self):
        client = FakeQdrantClient(
            exists=True, size=3072, payload_schema={"source": object()}
        )
        client.block_first_upsert = True
        return make_storage(client, dim=3072), client

    def test_same_source_replacements_do_not_interleave(self):
        storage, client = self._blocking_storage()
        errors = []

        def run(tag):
            try:
                storage.replace_by_source(
                    "doc.pdf", [tag], [[0.1]], [{"source": "doc.pdf", "text": tag}]
                )
            except Exception as exc:  # pragma: no cover - failure detail
                errors.append(exc)

        first = threading.Thread(target=run, args=("a",))
        second = threading.Thread(target=run, args=("b",))
        first.start()
        self.assertTrue(client.upsert_entered.wait(timeout=5))
        second.start()
        time.sleep(0.3)
        # Second replacement must be waiting: still inside the first upsert.
        self.assertEqual(client.ops, ["upsert-start"])
        client.release_upserts.set()
        first.join(timeout=5)
        second.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(
            client.ops,
            ["upsert-start", "upsert-end", "upsert-start", "upsert-end"],
        )

    def test_different_sources_run_in_parallel(self):
        storage, client = self._blocking_storage()
        errors = []

        def run(source, tag):
            try:
                storage.replace_by_source(
                    source, [tag], [[0.1]], [{"source": source, "text": tag}]
                )
            except Exception as exc:  # pragma: no cover - failure detail
                errors.append(exc)

        first = threading.Thread(target=run, args=("doc.pdf", "a"))
        first.start()
        self.assertTrue(client.upsert_entered.wait(timeout=5))
        other = threading.Thread(target=run, args=("other.pdf", "b"))
        other.start()
        other.join(timeout=5)
        self.assertFalse(other.is_alive())
        client.release_upserts.set()
        first.join(timeout=5)
        self.assertEqual(errors, [])


class ReplaceOrderTests(unittest.TestCase):
    def test_failed_upsert_leaves_old_version_intact(self):
        client = FakeQdrantClient(
            exists=True, size=3072, payload_schema={"source": object()}
        )
        client.fail_upsert = True
        storage = make_storage(client, dim=3072)
        with self.assertRaises(RuntimeError):
            storage.replace_by_source(
                "doc.pdf", ["new1"], [[0.1]], [{"source": "doc.pdf", "text": "new"}]
            )
        self.assertFalse(client.deleted)

    def test_stale_points_deleted_after_successful_upsert(self):
        scroll_points = [
            SimpleNamespace(id="old1", payload={"source": "doc.pdf"}),
            SimpleNamespace(id="old2", payload={"source": "doc.pdf"}),
            SimpleNamespace(id="new1", payload={"source": "doc.pdf"}),
        ]
        client = FakeQdrantClient(
            exists=True,
            size=3072,
            payload_schema={"source": object()},
            scroll_points=scroll_points,
        )
        storage = make_storage(client, dim=3072)
        storage.replace_by_source(
            "doc.pdf", ["new1"], [[0.1]], [{"source": "doc.pdf", "text": "new"}]
        )
        self.assertTrue(client.deleted)
        self.assertEqual(
            [str(p) for p in client.deleted_selector.points], ["old1", "old2"]
        )


class FakeEmbedClient:
    def __init__(self, dim):
        self.dim = dim
        self.calls = []
        self.models = self

    def embed_content(self, model=None, contents=None, config=None):
        self.calls.append({"model": model, "contents": contents, "config": config})
        embeddings = [SimpleNamespace(values=[0.1] * self.dim) for _ in contents]
        return SimpleNamespace(embeddings=embeddings)


class EmbedTextsTests(unittest.TestCase):
    def test_passes_output_dimensionality_and_task_type(self):
        fake = FakeEmbedClient(dim=768)
        settings = SimpleNamespace(embedding_model="test-embed", embedding_dim=768)
        with patch.object(data_loader, "get_gemini_client", return_value=fake), patch.object(
            data_loader, "get_settings", return_value=settings
        ):
            result = data_loader.embed_texts(["hello"], task_type="RETRIEVAL_QUERY")
        self.assertEqual(len(result[0]), 768)
        call = fake.calls[0]
        self.assertEqual(call["config"].output_dimensionality, 768)
        self.assertIn("RETRIEVAL_QUERY", str(call["config"].task_type))


def _minimal_pdf() -> bytes:
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length 35 >>\nstream\nBT /F1 24 Tf 100 700 Td (Hello RAG) Tj ET\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    return bytes(out)


class LoadAndChunkPdfTests(unittest.TestCase):
    def test_extracts_text_from_minimal_pdf(self):
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}):
            config.get_settings.cache_clear()
            try:
                settings = config.get_settings()
                settings.uploads_dir.mkdir(parents=True, exist_ok=True)
                pdf_path = settings.uploads_dir / "_unittest_sample.pdf"
                pdf_path.write_bytes(_minimal_pdf())
                try:
                    chunks = data_loader.load_and_chunk_pdf(pdf_path)
                finally:
                    pdf_path.unlink(missing_ok=True)
            finally:
                config.get_settings.cache_clear()
        self.assertTrue(any("Hello RAG" in text for text, _page in chunks))
        self.assertTrue(all(page == 1 for _text, page in chunks))

    def test_junk_prefixed_pdf_accepted(self):
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}):
            config.get_settings.cache_clear()
            try:
                settings = config.get_settings()
                settings.uploads_dir.mkdir(parents=True, exist_ok=True)
                pdf_path = settings.uploads_dir / "_unittest_junk.pdf"
                pdf_path.write_bytes(b"JUNKJUNK" + _minimal_pdf())
                try:
                    chunks = data_loader.load_and_chunk_pdf(pdf_path)
                finally:
                    pdf_path.unlink(missing_ok=True)
            finally:
                config.get_settings.cache_clear()
        self.assertTrue(any("Hello RAG" in text for text, _page in chunks))


class TruncateTests(unittest.TestCase):
    def test_sources_track_kept_contexts(self):
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}):
            config.get_settings.cache_clear()
            from main import _truncate_contexts_and_sources

            contexts, sources = _truncate_contexts_and_sources(
                ["a" * 10, "b" * 10, "c" * 10], ["s1", "s2", "s3"], 15
            )
        self.assertEqual(contexts, ["a" * 10, "b" * 5])
        self.assertEqual(sources, ["s1", "s2"])


class PayloadIndexTests(unittest.TestCase):
    def test_creates_source_index_when_missing(self):
        client = FakeQdrantClient(exists=True, size=3072, payload_schema={})
        storage = make_storage(client, dim=3072)
        storage.delete_by_source("doc.pdf")
        self.assertEqual(len(client.indexes), 1)
        _name, field_name, field_schema = client.indexes[0]
        self.assertEqual(field_name, "source")
        self.assertIn("keyword", str(field_schema).lower())

    def test_skips_index_when_present(self):
        client = FakeQdrantClient(exists=True, size=3072, payload_schema={"source": object()})
        storage = make_storage(client, dim=3072)
        storage.delete_by_source("doc.pdf")
        self.assertEqual(client.indexes, [])


def make_search_storage(client, threshold):
    storage = QdrantStorage.__new__(QdrantStorage)
    storage.collection = "docs"
    storage.dim = 3072
    storage.client = client
    storage.score_threshold = threshold
    return storage


class SearchTests(unittest.TestCase):
    def test_score_threshold_passed_when_configured(self):
        client = FakeQdrantClient(exists=True, size=3072)
        storage = make_search_storage(client, 0.5)
        storage.search([0.1] * 3072, 5)
        self.assertEqual(client.query_kwargs.get("score_threshold"), 0.5)

    def test_no_threshold_by_default(self):
        client = FakeQdrantClient(exists=True, size=3072)
        storage = make_search_storage(client, 0.0)
        storage.search([0.1] * 3072, 5)
        self.assertIsNone(client.query_kwargs.get("score_threshold"))

    def test_page_label_in_sources(self):
        points = [
            SimpleNamespace(payload={"text": "hello", "source": "doc.pdf", "page": 4}),
            SimpleNamespace(payload={"text": "world", "source": "doc.pdf"}),
        ]
        client = FakeQdrantClient(exists=True, size=3072, search_points=points)
        storage = make_search_storage(client, 0.0)
        result = storage.search([0.1] * 3072, 5)
        self.assertEqual(result["sources_by_context"], ["doc.pdf (p. 4)", "doc.pdf"])


class ListSourcesTests(unittest.TestCase):
    def test_counts_chunks_per_source(self):
        points = [
            SimpleNamespace(payload={"source": "b.pdf"}),
            SimpleNamespace(payload={"source": "a.pdf"}),
            SimpleNamespace(payload={"source": "a.pdf"}),
            SimpleNamespace(payload={}),
        ]
        client = FakeQdrantClient(exists=True, size=3072, scroll_points=points)
        storage = make_search_storage(client, 0.0)
        self.assertEqual(
            storage.list_sources(),
            [{"source": "a.pdf", "chunks": 2}, {"source": "b.pdf", "chunks": 1}],
        )

    def test_missing_collection_returns_empty(self):
        client = FakeQdrantClient(exists=False, size=None)
        storage = make_search_storage(client, 0.0)
        self.assertEqual(storage.list_sources(), [])


class FakeDocumentsStorage:
    deleted = []

    def list_sources(self):
        return []

    def delete_by_source(self, source):
        FakeDocumentsStorage.deleted.append(source)


class DocumentsEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}):
            config.get_settings.cache_clear()
            import main as main_mod

            cls.main = main_mod

    def setUp(self):
        FakeDocumentsStorage.deleted = []

    def _request(self, method, path, production, localhost):
        import dataclasses

        from fastapi.testclient import TestClient

        main = self.main
        fake_settings = dataclasses.replace(
            main.settings, inngest_is_production=production
        )
        with patch.object(main, "settings", fake_settings), patch.object(
            main, "_is_localhost_client", return_value=localhost
        ), patch.object(main, "QdrantStorage", FakeDocumentsStorage):
            client = TestClient(main.app, base_url="http://127.0.0.1")
            return client.request(method, path)

    def test_documents_blocked_for_non_localhost_in_production(self):
        response = self._request("GET", "/documents", production=True, localhost=False)
        self.assertEqual(response.status_code, 403)

    def test_documents_allowed_for_localhost_in_production(self):
        response = self._request("GET", "/documents", production=True, localhost=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"documents": []})

    def test_delete_blocked_for_non_localhost_in_production(self):
        response = self._request(
            "DELETE", "/documents/doc.pdf", production=True, localhost=False
        )
        self.assertEqual(response.status_code, 403)
        self.assertEqual(FakeDocumentsStorage.deleted, [])

    def test_delete_allowed_for_localhost_in_production(self):
        response = self._request(
            "DELETE", "/documents/doc.pdf", production=True, localhost=True
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(FakeDocumentsStorage.deleted, ["doc.pdf"])


class StreamlitAppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "test-key"}):
            config.get_settings.cache_clear()
            import streamlit_app as app_mod

            cls.app = app_mod

    def test_oversized_upload_rejected(self):
        limit = self.app.settings.max_pdf_file_bytes
        fake = SimpleNamespace(
            name="big.pdf", getbuffer=lambda: b"%PDF-" + b"x" * limit
        )
        with self.assertRaises(ValueError):
            self.app.save_uploaded_pdf(fake)

    def test_non_pdf_rejected(self):
        fake = SimpleNamespace(name="x.pdf", getbuffer=lambda: b"not a pdf")
        with self.assertRaises(ValueError):
            self.app.save_uploaded_pdf(fake)

    def test_junk_prefixed_header_accepted(self):
        self.assertTrue(self.app._is_pdf_bytes(b"junkjunk%PDF-1.4"))
        self.assertFalse(self.app._is_pdf_bytes(b"not a pdf"))

    def test_failed_run_raises(self):
        with patch.object(
            self.app, "fetch_runs", return_value=[{"status": "Failed"}]
        ):
            with self.assertRaises(RuntimeError):
                self.app.wait_for_run_output(
                    "evt", timeout_s=5, poll_interval_s=0.01
                )


if __name__ == "__main__":
    unittest.main()
