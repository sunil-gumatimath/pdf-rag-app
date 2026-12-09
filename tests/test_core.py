import gc
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from config import (
    Settings,
    safe_upload_path,
    sanitize_upload_filename,
    validate_settings,
)
from custom_types import IngestPDFEventData, QueryPDFEventData
from rate_limit import SQLiteRateLimiter


def make_settings(base: Path, **overrides) -> Settings:
    values = {
        "google_api_key": "test-key",
        "inngest_app_id": "rag_app",
        "inngest_is_production": False,
        "inngest_signing_key": None,
        "inngest_event_key": None,
        "documents_token": None,
        "inngest_api_base": "http://127.0.0.1:8288/v1",
        "qdrant_url": "http://127.0.0.1:6333",
        "qdrant_api_key": None,
        "qdrant_collection": "docs",
        "embedding_model": "gemini-embedding-001",
        "embedding_dim": 3072,
        "llm_model": "gemini-3.6-flash",
        "uploads_dir": base / "uploads",
        "rate_limit_db_path": base / ".rate_limit.sqlite3",
        "max_pdf_file_bytes": 25 * 1024 * 1024,
        "max_pdf_pages": 1000,
        "max_chunks_per_pdf": 5000,
        "max_question_chars": 1000,
        "max_context_chars": 12000,
        "max_top_k": 20,
        "search_score_threshold": 0.0, 
        "rate_limit_per_minute": 30,
        "rate_limit_window_seconds": 60,
    }
    values.update(overrides)
    return Settings(**values)


class RateLimiterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "rl.sqlite3"
        self.limiter = SQLiteRateLimiter(
            db_path=self.db_path, max_requests=2, window_seconds=60
        )

    def tearDown(self):
        gc.collect()  # release any lingering sqlite handles (Windows)
        self.tmp.cleanup()

    def test_allows_up_to_max_then_denies_same_key(self):
        self.assertTrue(self.limiter.allow("k"))
        self.assertTrue(self.limiter.allow("k"))
        self.assertFalse(self.limiter.allow("k"))
        self.assertTrue(self.limiter.allow("other"))

    def test_expired_events_no_longer_count(self):
        self.assertTrue(self.limiter.allow("k"))
        self.assertTrue(self.limiter.allow("k"))
        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.execute("UPDATE rate_limit_events SET ts = ts - 3600")
            conn.commit()
        finally:
            conn.close()
        self.assertTrue(self.limiter.allow("k"))


class SanitizeTests(unittest.TestCase):
    def test_strips_directory_traversal(self):
        self.assertEqual(sanitize_upload_filename("../../evil.pdf"), "evil.pdf")

    def test_rejects_non_pdf(self):
        with self.assertRaises(ValueError):
            sanitize_upload_filename("notes.txt")


class IngestDataTests(unittest.TestCase):
    def test_valid_filename_only_path_accepted(self):
        event = IngestPDFEventData(pdf_path="  report.pdf ", source_id=" report.pdf ")
        self.assertEqual(event.pdf_path, "report.pdf")
        self.assertEqual(event.source_id, "report.pdf")

    def test_paths_with_directories_rejected(self):
        for bad in ("../evil.pdf", "a/b.pdf", "a\\b.pdf"):
            with self.assertRaises(ValueError):
                IngestPDFEventData(pdf_path=bad)

    def test_dotfile_and_non_pdf_rejected(self):
        for bad in (".hidden.pdf", "notes.txt"):
            with self.assertRaises(ValueError):
                IngestPDFEventData(pdf_path=bad)

    def test_blank_source_id_rejected(self):
        with self.assertRaises(ValueError):
            IngestPDFEventData(pdf_path="report.pdf", source_id="   ")


class SafeUploadPathTests(unittest.TestCase):
    def test_explicit_uploads_dir_used(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = safe_upload_path("doc.pdf", Path(tmp))
            self.assertEqual(path, (Path(tmp) / "doc.pdf").resolve())

    def test_traversal_name_stripped_to_uploads_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = safe_upload_path("../../evil.pdf", Path(tmp))
            self.assertEqual(path.parent, Path(tmp).resolve())


class QueryDataTests(unittest.TestCase):
    def test_question_is_stripped(self):
        self.assertEqual(QueryPDFEventData(question="  hello?  ").question, "hello?")

    def test_top_k_above_old_hardcoded_limit_passes_to_settings_clamp(self):
        # main.py clamps top_k to settings.max_top_k; the event model must
        # not impose its own competing limit.
        self.assertEqual(QueryPDFEventData(question="q", top_k=50).top_k, 50)


class SettingsTests(unittest.TestCase):
    def test_invalid_bool_env_raises(self):
        with patch.dict(os.environ, {"INNGEST_IS_PRODUCTION": "ture"}):
            with self.assertRaises(ValueError):
                config._get_bool("INNGEST_IS_PRODUCTION", False)

    def test_production_requires_signing_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(
                Path(tmp), inngest_is_production=True, inngest_signing_key=None
            )
            with self.assertRaises(ValueError):
                validate_settings(settings)

    def test_cloud_api_base_allowed_in_production(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(
                Path(tmp),
                inngest_is_production=True,
                inngest_signing_key="signing-key",
                inngest_event_key="event-key",
                documents_token="documents-token",
                inngest_api_base="https://api.inngest.com/v1",
            )
            validate_settings(settings)  # must not raise

    def test_production_requires_event_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(
                Path(tmp),
                inngest_is_production=True,
                inngest_signing_key="signing-key",
                inngest_event_key=None,
                documents_token="documents-token",
            )
            with self.assertRaises(ValueError):
                validate_settings(settings)

    def test_production_requires_documents_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(
                Path(tmp),
                inngest_is_production=True,
                inngest_signing_key="signing-key",
                inngest_event_key="event-key",
                documents_token=None,
            )
            with self.assertRaises(ValueError):
                validate_settings(settings)

    def test_embed_dim_outside_supported_range_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad in (100, 127, 3073, 99999):
                settings = make_settings(Path(tmp), embedding_dim=bad)
                with self.assertRaises(ValueError):
                    validate_settings(settings)

    def test_pdf_page_and_chunk_caps_must_be_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            for overrides in ({"max_pdf_pages": 0}, {"max_chunks_per_pdf": -1}):
                settings = make_settings(Path(tmp), **overrides)
                with self.assertRaises(ValueError):
                    validate_settings(settings)

    def test_ui_settings_load_without_google_key(self):
        with patch.dict(os.environ):
            os.environ.pop("GOOGLE_API_KEY", None)
            os.environ.pop("INNGEST_IS_PRODUCTION", None)
            ui = config.load_ui_settings()
        self.assertFalse(hasattr(ui, "google_api_key"))
        self.assertTrue(ui.uploads_dir.is_absolute())

    def test_project_path_escape_rejected(self):
        with self.assertRaises(ValueError):
            config._resolve_project_path("../outside", "UPLOADS_DIR")

    def test_non_localhost_api_base_rejected_in_dev(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = make_settings(
                Path(tmp), inngest_api_base="http://example.com/v1"
            )
            with self.assertRaises(ValueError):
                validate_settings(settings)

    def test_score_threshold_out_of_range_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad in (-0.1, 1.0, 1.5):
                settings = make_settings(Path(tmp), search_score_threshold=bad)
                with self.assertRaises(ValueError):
                    validate_settings(settings)

    def test_score_threshold_in_range_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            validate_settings(make_settings(Path(tmp), search_score_threshold=0.5))


if __name__ == "__main__":
    unittest.main()
