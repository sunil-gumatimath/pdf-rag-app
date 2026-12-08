from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from config import get_settings


class QdrantStorage:
    def __init__(self) -> None:
        settings = get_settings()
        self.collection = settings.qdrant_collection
        self.dim = settings.embedding_dim
        self.client = QdrantClient(
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            timeout=30,
        )

    def _verify_dim(self) -> None:
        info = self.client.get_collection(self.collection)
        vectors = info.config.params.vectors
        size = getattr(vectors, "size", None)
        if size is not None and size != self.dim:
            raise ValueError(
                f"Qdrant collection '{self.collection}' has vector size {size}, "
                f"but EMBED_DIM is {self.dim}. Recreate the collection or fix EMBED_DIM."
            )

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            self._verify_dim()
            return
        try:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
        except Exception:
            # Another process may have created it between check and create.
            if self.client.collection_exists(self.collection):
                self._verify_dim()
                return
            raise

    def ping(self) -> bool:
        self.client.get_collections()
        return True

    def delete_by_source(self, source_id: str) -> None:
        # Ensure first: a dimension mismatch must fail here, before any
        # existing points are deleted.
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

    def upsert(
        self,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict],
    ) -> None:
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ValueError("ids, vectors, and payloads must have the same length.")

        self._ensure_collection()
        points = [
            PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i])
            for i in range(len(ids))
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vector: list[float], top_k: int = 5) -> dict[str, list[str]]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")

        if not self.client.collection_exists(self.collection):
            return {"contexts": [], "sources": [], "sources_by_context": []}

        results = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            with_payload=True,
            limit=top_k,
        )

        contexts: list[str] = []
        sources_by_context: list[str] = []
        sources: set[str] = set()

        for point in results.points:
            payload = getattr(point, "payload", None) or {}
            text = payload.get("text", "")
            source = payload.get("source", "")

            if isinstance(text, str) and text.strip():
                contexts.append(text.strip())
                sources_by_context.append(source.strip() if isinstance(source, str) else "")

            if isinstance(source, str) and source.strip():
                sources.add(source.strip())

        return {
            "contexts": contexts,
            "sources": sorted(sources),
            "sources_by_context": sources_by_context,
        }
