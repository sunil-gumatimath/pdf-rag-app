import gc
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import config
from config import Settings, sanitize_upload_filename, validate_settings
from custom_types import QueryPDFEventData
from rate_limit import SQLiteRateLimiter


def make_settings(base: Path, **overrides) -> Settings:
    values = {
        "google_api_key": "test-key",
        "inngest_app_id": "rag_app",
        "inngest_is_production": False,
        "inngest_signing_key": None,
        "inngest_event_key": None,
        "inngest_api_base": "http://127.0.0.1:8288/v1",
        "qdrant_url": "http://127.0.0.1:6333",
        "qdrant_api_key": None,
        "qdrant_collection": "docs",
        "embedding_model": "gemini-embedding-001",
        "embedding_dim": 3072,
        "llm_model": "gemini-3-flash-preview",
        "uploads_dir": base / "uploads",
        "rate_limit_db_path": base / ".rate_limit.sqlite3",
        "max_pdf_file_bytes": 25 * 1024 * 1024,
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
                inngest_api_base="https://api.inngest.com/v1",
            )
            validate_settings(settings)  # must not raise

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
