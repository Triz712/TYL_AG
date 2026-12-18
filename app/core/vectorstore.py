"""Persistent ChromaDB vector store backed by local sentence-transformers embeddings."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.config import get_settings

logger = logging.getLogger(__name__)

EmbedderFn = Callable[[list[str]], list[list[float]]]


class SentenceTransformerEmbedder:
    """Lazy-loading wrapper around `sentence-transformers` (default: all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str | None = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model_name
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading sentence-transformers model '%s'...", self.model_name)
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def __call__(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [vec.tolist() for vec in vectors]


class InterviewVectorStore:
    """Persistent ChromaDB store for historical interview questions and candidate feedback."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        collection_name: str | None = None,
        embedder: EmbedderFn | None = None,
    ) -> None:
        settings = get_settings()
        self.persist_dir = Path(persist_dir) if persist_dir else settings.resolved_chroma_dir
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name or settings.chroma_collection_name
        self.embedder: EmbedderFn = embedder or SentenceTransformerEmbedder()

        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return total number of embedded records in the collection."""
        return self.collection.count()

    def reset_collection(self) -> None:
        """Drop and recreate the collection for a clean re-ingestion."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Reset ChromaDB collection '%s'.", self.collection_name)

    def upsert_records(
        self,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
        batch_size: int = 100,
    ) -> int:
        """Embed and upsert interview records into ChromaDB in batches."""
        total = len(ids)
        if total == 0:
            return 0

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_ids = ids[start:end]
            batch_docs = documents[start:end]
            batch_meta = metadatas[start:end]
            batch_embeddings = self.embedder(batch_docs)
            self.collection.upsert(
                ids=batch_ids,
                documents=batch_docs,
                metadatas=batch_meta,
                embeddings=batch_embeddings,
            )
        logger.info("Upserted %d records into ChromaDB collection '%s'.", total, self.collection_name)
        return total

    def query(
        self,
        query_text: str,
        n_results: int = 20,
        company: str | None = None,
        role: str | None = None,
        round_type: str | None = None,
        min_year: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run metadata-filtered semantic search and return normalized hit dictionaries."""
        total_docs = self.count()
        if total_docs == 0:
            return []

        conditions: list[dict[str, Any]] = []
        if company:
            conditions.append({"company": {"$eq": company}})
        if role:
            conditions.append({"role": {"$eq": role}})
        if round_type:
            conditions.append({"round_type": {"$eq": round_type}})
        if min_year is not None:
            conditions.append({"year": {"$gte": int(min_year)}})

        where: dict[str, Any] | None = None
        if len(conditions) == 1:
            where = conditions[0]
        elif len(conditions) > 1:
            where = {"$and": conditions}

        query_embedding = self.embedder([query_text])
        effective_n = max(1, min(n_results, total_docs))

        try:
            raw = self.collection.query(
                query_embeddings=query_embedding,
                n_results=effective_n,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            # Handle case where filtered subset has fewer items than effective_n in some Chroma versions
            logger.warning("ChromaDB query retry without strict n_results cap: %s", exc)
            raw = self.collection.query(
                query_embeddings=query_embedding,
                n_results=min(10, total_docs),
                where=where,
                include=["documents", "metadatas", "distances"],
            )

        ids_list = raw.get("ids", [[]])[0]
        docs_list = raw.get("documents", [[]])[0]
        metas_list = raw.get("metadatas", [[]])[0]
        dists_list = raw.get("distances", [[]])[0]

        results: list[dict[str, Any]] = []
        for rec_id, doc, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            # Chroma cosine distance is in [0, 2]; convert to similarity in [0, 1]
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            results.append(
                {
                    "id": rec_id,
                    "document": doc,
                    "metadata": meta or {},
                    "distance": float(dist),
                    "similarity": round(similarity, 4),
                }
            )
        return results

    def get_by_metadata(
        self,
        company: str | None = None,
        role: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Fetch raw records matching metadata filters without semantic ranking."""
        conditions: list[dict[str, Any]] = []
        if company:
            conditions.append({"company": {"$eq": company}})
        if role:
            conditions.append({"role": {"$eq": role}})

        where: dict[str, Any] | None = None
        if len(conditions) == 1:
            where = conditions[0]
        elif len(conditions) > 1:
            where = {"$and": conditions}

        raw = self.collection.get(where=where, limit=limit, include=["documents", "metadatas"])
        results: list[dict[str, Any]] = []
        for rec_id, doc, meta in zip(
            raw.get("ids", []), raw.get("documents", []), raw.get("metadatas", [])
        ):
            results.append({"id": rec_id, "document": doc, "metadata": meta or {}})
        return results


_default_vector_store: InterviewVectorStore | None = None


def get_vector_store() -> InterviewVectorStore:
    """Return the singleton persistent ChromaDB vector store."""
    global _default_vector_store
    if _default_vector_store is None:
        _default_vector_store = InterviewVectorStore()
    return _default_vector_store
