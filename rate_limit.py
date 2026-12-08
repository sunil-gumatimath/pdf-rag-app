from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path


class SQLiteRateLimiter:
    def __init__(
        self,
        db_path: Path,
        max_requests: int,
        window_seconds: int = 60,
    ) -> None:
        self.db_path = db_path
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            str(self.db_path), timeout=30, check_same_thread=False
        )
        connection.execute("PRAGMA journal_mode=WAL;")
        connection.execute("PRAGMA synchronous=NORMAL;")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS rate_limit_events (
                    key TEXT NOT NULL,
                    ts REAL NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_rate_limit_events_key_ts
                ON rate_limit_events (key, ts)
                """
            )
            connection.commit()

    def allow(self, key: str) -> bool:
        now = time.time()
        cutoff = now - self.window_seconds

        with self._lock:
            with self._connect() as connection:
                connection.execute(
                    "DELETE FROM rate_limit_events WHERE ts < ?",
                    (cutoff,),
                )

                current_count = connection.execute(
                    "SELECT COUNT(*) FROM rate_limit_events WHERE key = ? AND ts >= ?",
                    (key, cutoff),
                ).fetchone()[0]

                if current_count >= self.max_requests:
                    connection.commit()
                    return False

                connection.execute(
                    "INSERT INTO rate_limit_events (key, ts) VALUES (?, ?)",
                    (key, now),
                )
                connection.commit()
                return True
