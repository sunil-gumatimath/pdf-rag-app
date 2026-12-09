from __future__ import annotations

import threading
from collections.abc import Iterable
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    VectorParams,
)

from config import get_settings

UPSERT_BATCH_SIZE = 256


class QdrantConfigError(ValueError):
    """Server-side misconfiguration (e.g. EMBED_DIM vs collection size).

    Subclasses ValueError for existing callers, but main.py maps it to
    503 instead of blaming the request with a 400.
    """


@lru_cache(maxsize=1)
def _get_qdrant_client() -> QdrantClient:
    settings = get_settings()
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=30,
    )


class QdrantStorage:
    # Per-source locks serialize delete+upsert replacement pairs (and deletes)
    # for the same source_id across threads, while different sources still
    # run in parallel. Reentrant so replace_by_source can call
    # delete_by_source while holding the lock. Process-wide: this
    # deployment runs a single uvicorn worker.
    _source_locks: dict[str, threading.RLock] = {}
    _source_locks_guard = threading.Lock()

    @classmethod
    def _source_lock(cls, source_id: str) -> threading.RLock:
        with cls._source_locks_guard:
            return cls._source_locks.setdefault(source_id, threading.RLock())

    def __init__(self) -> None:
        settings = get_settings()
        self.collection = settings.qdrant_collection
        self.dim = settings.embedding_dim
        self.score_threshold = settings.search_score_threshold
        self.client = _get_qdrant_client()

    def _verify_dim(self):
        info = self.client.get_collection(self.collection)
        vectors = info.config.params.vectors
        if isinstance(vectors, dict):
            raise QdrantConfigError(
                f"Qdrant collection '{self.collection}' uses named vectors, "
                "which this app does not support. Recreate the collection "
                "with a single unnamed vector."
            )
        size = getattr(vectors, "size", None)
        if size is None:
            raise QdrantConfigError(
                f"Qdrant collection '{self.collection}' has an unsupported "
                "vector configuration (no single vector size). Recreate it."
            )
        if size != self.dim:
            raise QdrantConfigError(
                f"Qdrant collection '{self.collection}' has vector size {size}, "
                f"but EMBED_DIM is {self.dim}. Recreate the collection or fix EMBED_DIM."
            )
        return info

    def _ensure_source_index(self, info) -> None:
        schema = (getattr(info, "payload_schema", None) or {}) if info else {}
        if "source" in schema:
            return
        self.client.create_payload_index(
            collection_name=self.collection,
            field_name="source",
            field_schema=PayloadSchemaType.KEYWORD,
        )

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            info = self._verify_dim()
            self._ensure_source_index(info)
            return
        try:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
        except Exception:
            # Another process may have created it between check and create.
            if self.client.collection_exists(self.collection):
                info = self._verify_dim()
                self._ensure_source_index(info)
                return
            raise
        self._ensure_source_index(None)

    def ping(self) -> bool:
        self.client.get_collections()
        return True

    def health_check(self) -> bool:
        """Ping Qdrant and, if the collection exists, verify its dimension."""
        self.ping()
        if self.client.collection_exists(self.collection):
            self._verify_dim()
        return True

    def delete_by_source(self, source_id: str) -> None:
        with self._source_lock(source_id):
            self._delete_by_source_locked(source_id)

    def _delete_by_source_locked(self, source_id: str) -> None:
        # Nothing to delete (and nothing to create) when the collection
        # does not exist yet. When it does, ensure first: a dimension
        # mismatch must fail here, before any points are deleted.
        if not self.client.collection_exists(self.collection):
            return
        self._ensure_collection()
        self.client.delete(
            collection_name=self.collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="source",
                            match=MatchValue(value=source_id),
                        )
                    ]
                )
            ),
        )

    def _source_point_ids(self, source_id: str) -> list[str]:
        ids: list[str] = []
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="source",
                            match=MatchValue(value=source_id),
                        )
                    ]
                ),
                limit=256,
                offset=offset,
                with_payload=False,
            )
            ids.extend(str(point.id) for point in points)
            if next_offset is None:
                break
            offset = next_offset
        return ids

    def replace_by_source(
        self,
        source_id: str,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict],
    ) -> None:
        self.replace_by_source_batches(source_id, [(ids, vectors, payloads)])

    def replace_by_source_batches(
        self,
        source_id: str,
        batches: Iterable[tuple[list[str], list[list[float]], list[dict]]],
    ) -> None:
        # Upsert every batch first, then delete stale points: a failed
        # upsert leaves the old version intact. The whole sequence is
        # serialized per source, so concurrent replacements cannot
        # interleave into a mix of versions. Bounded-memory callers pass
        # a generator that embeds + yields one batch at a time.
        # Shortcut: a hard crash after the last upsert but before the
        # stale sweep leaves old tail chunks searchable until the next
        # replace of this source (Inngest retries the step, which sweeps);
        # upgrade to a manifest-point reconcile only if that ever bites.
        with self._source_lock(source_id):
            new_ids: set[str] = set()
            for ids, vectors, payloads in batches:
                self.upsert(ids, vectors, payloads)
                new_ids.update(ids)
            stale_ids = [
                pid
                for pid in self._source_point_ids(source_id)
                if pid not in new_ids
            ]
            if stale_ids:
                self.client.delete(
                    collection_name=self.collection,
                    points_selector=PointIdsList(points=stale_ids),
                )

    def upsert(
        self,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict],
    ) -> None:
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ValueError("ids, vectors, and payloads must have the same length.")

        self._ensure_collection()
        # Batch the HTTP requests: one giant upsert of a large document
        # (thousands of 3072-dim vectors) blows past timeouts/payloads.
        for start in range(0, len(ids), UPSERT_BATCH_SIZE):
            points = [
                PointStruct(
                    id=ids[i], vector=vectors[i], payload=payloads[i]
                )
                for i in range(start, min(start + UPSERT_BATCH_SIZE, len(ids)))
            ]
            self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vector: list[float], top_k: int = 5) -> dict[str, list[str]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        if not self.client.collection_exists(self.collection):
            return {"contexts": [], "sources_by_context": []}

        # Same fail-fast dimension check as the write paths, so a changed
        # EMBED_DIM breaks queries loudly instead of as an opaque 400.
        self._verify_dim()

        threshold = self.score_threshold
        results = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            with_payload=True,
            limit=top_k,
            score_threshold=threshold if threshold and threshold > 0 else None,
        )

        contexts: list[str] = []
        sources_by_context: list[str] = []

        for point in results.points:
            payload = getattr(point, "payload", None) or {}
            text = payload.get("text", "")
            source = payload.get("source", "")

            label = source.strip() if isinstance(source, str) else ""
            page = payload.get("page")
            if label and isinstance(page, int) and not isinstance(page, bool) and page > 0:
                label = f"{label} (p. {page})"

            if isinstance(text, str) and text.strip():
                contexts.append(text.strip())
                sources_by_context.append(label)

        return {
            "contexts": contexts,
            "sources_by_context": sources_by_context,
        }

    def list_sources(self) -> list[dict]:
        if not self.client.collection_exists(self.collection):
            return []

        # Server-side facet count: one call instead of scrolling every
        # point in the collection on each UI interaction. exact=True
        # because the default counts are sampled approximations.
        response = self.client.facet(
            collection_name=self.collection,
            key="source",
            limit=10000,
            exact=True,
        )
        counts: dict[str, int] = {}
        # qdrant-client 1.17: FacetResponse.hits of FacetValueHit(value, count).
        hits = getattr(response, "hits", None)
        if hits is None:
            hits = getattr(response, "points", []) or []
        for hit in hits:
            source = getattr(hit, "value", None) or getattr(hit, "key", None)
            count = getattr(hit, "count", 0)
            if (
                isinstance(source, str)
                and source.strip()
                and isinstance(count, int)
                and count > 0
            ):
                counts[source.strip()] = count

        return [{"source": s, "chunks": counts[s]} for s in sorted(counts)]
