from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Callable

from .chunking import RecursiveChunker, _dot, compute_similarity
from .embeddings import _mock_embed
from .models import Document


# ---------------------------------------------------------------------------
# Optional heavy deps — imported lazily so the module loads even without them
# ---------------------------------------------------------------------------

def _try_import_faiss():
    try:
        import faiss
        return faiss
    except ImportError:
        return None


def _try_import_numpy():
    try:
        import numpy as np
        return np
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# FAISS index factory
# ---------------------------------------------------------------------------

class FaissIndex:
    """
    Wraps a FAISS index that combines IVF, PQ and HNSW according to the
    corpus size so the caller never has to choose manually.

    Strategy
    --------
    * n < 1 000          → Flat (exact search — too small to benefit from ANN)
    * 1 000 ≤ n < 10 000 → IVF + PQ  (IVFx,PQy)
    * n ≥ 10 000         → HNSW + PQ (HNSWx,PQy)

    All vectors are L2-normalised before being added so that inner-product
    search is equivalent to cosine similarity.
    """

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._faiss = _try_import_faiss()
        self._np = _try_import_numpy()
        self._index = None          # built lazily on first call to build()
        self._ids: list[str] = []   # positional id → external chunk id

    # ------------------------------------------------------------------
    def _make_index(self, n: int):
        faiss = self._faiss
        d = self.dim

        if n < 1_000:
            return faiss.IndexFlatIP(d)

        # PQ sub-quantiser count: must divide d evenly, keep ≤ 32
        m_pq = min(32, d // 4) if d % 4 == 0 else min(16, d // 8) if d % 8 == 0 else 1
        m_pq = max(1, m_pq)
        nbits = 8  # 256 centroids per sub-quantiser

        if n < 10_000:
            nlist = max(4, int(n ** 0.5))
            quantizer = faiss.IndexFlatIP(d)
            index = faiss.IndexIVFPQ(quantizer, d, nlist, m_pq, nbits)
            index.metric_type = faiss.METRIC_INNER_PRODUCT
        else:
            # HNSW coarse quantiser + PQ refine
            M_hnsw = 32
            hnsw_q = faiss.IndexHNSWFlat(d, M_hnsw, faiss.METRIC_INNER_PRODUCT)
            index = faiss.IndexIVFPQ(hnsw_q, d, max(4, int(n ** 0.5)), m_pq, nbits)
            index.metric_type = faiss.METRIC_INNER_PRODUCT

        return index

    def build(self, vectors: list[list[float]], ids: list[str]) -> None:
        """Train and populate the index with *all* vectors at once."""
        if not self._faiss or not self._np:
            return
        np = self._np
        mat = np.array(vectors, dtype="float32")
        # L2-normalise
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat /= norms

        self._index = self._make_index(len(vectors))
        if hasattr(self._index, "train"):
            self._index.train(mat)
        self._index.add(mat)
        self._ids = list(ids)

    def search(self, query_vec: list[float], top_k: int) -> list[tuple[str, float]]:
        """Return [(chunk_id, score)] sorted best-first."""
        if not self._faiss or not self._np or self._index is None:
            return []
        np = self._np
        q = np.array([query_vec], dtype="float32")
        q /= (np.linalg.norm(q) or 1.0)
        k = min(top_k, len(self._ids))
        scores, indices = self._index.search(q, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append((self._ids[idx], float(score)))
        return results


# ---------------------------------------------------------------------------
# Reranker  (cross-encoder if available, else cosine fallback)
# ---------------------------------------------------------------------------

class Reranker:
    """
    Re-score a shortlist of (chunk_id, content, score) triples.

    Uses a cross-encoder model when sentence-transformers is installed;
    otherwise falls back to cosine similarity re-scoring (no-op improvement).
    """

    _CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self) -> None:
        self._model = None
        try:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self._CROSS_ENCODER_MODEL)
        except Exception:
            self._model = None

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """
        candidates: list of dicts with at least {"content": str, "score": float, ...}
        Returns the top_k candidates re-sorted by cross-encoder score (or original score).
        """
        if not candidates:
            return []

        if self._model is not None:
            pairs = [(query, c["content"]) for c in candidates]
            ce_scores = self._model.predict(pairs)
            for cand, ce_score in zip(candidates, ce_scores):
                cand["rerank_score"] = float(ce_score)
            candidates.sort(key=lambda c: c["rerank_score"], reverse=True)
        else:
            # Fallback: keep original ANN scores
            candidates.sort(key=lambda c: c.get("score", 0.0), reverse=True)

        return candidates[:top_k]


# ---------------------------------------------------------------------------
# Main store
# ---------------------------------------------------------------------------

class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB if available; falls back to an in-memory store.
    The embedding_fn parameter allows injection of mock embeddings for tests.

    FAISS (IVF-PQ / HNSW-PQ) is used for fast ANN retrieval on top of
    ChromaDB or the in-memory store.  A cross-encoder Reranker re-scores
    the ANN shortlist before returning the final top-K results.

    Additional helpers
    ------------------
    * ``ingest_folder(folder, glob)`` — read .txt / .md files and add them.
    * ``search(query, top_k)``        — ANN + rerank, returns top_k dicts.
    * ``search_with_filter(...)``     — metadata pre-filter then search.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0
        self._reranker = Reranker()
        self._faiss_index: FaissIndex | None = None

        # ---- detect embedding dimension ----
        _probe = self._embedding_fn("probe")
        self._dim = len(_probe)

        # TODO: initialize chromadb client + collection
        try:
            import chromadb

            self._chroma_client = chromadb.Client()
            self._collection = self._chroma_client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            self._use_chroma = True
        except Exception:
            self._use_chroma = False
            self._collection = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_record(self, doc: Document) -> dict[str, Any]:
        # TODO: build a normalized stored record for one document
        embedding = self._embedding_fn(doc.content)
        chunk_id = doc.id if doc.id else str(uuid.uuid4())
        meta = {**doc.metadata, "doc_id": doc.id}
        return {
            "id": chunk_id,
            "content": doc.content,
            "embedding": embedding,
            "metadata": meta,
        }

    def _search_records(
        self,
        query: str,
        records: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        # TODO: run in-memory similarity search over provided records
        if not records:
            return []
        q_emb = self._embedding_fn(query)

        # Try FAISS first when the index has been built
        if self._faiss_index is not None and self._faiss_index._index is not None:
            id_set = {r["id"] for r in records}
            raw = self._faiss_index.search(q_emb, top_k * 4)
            candidates = []
            for chunk_id, score in raw:
                if chunk_id not in id_set:
                    continue
                # find full record
                for r in records:
                    if r["id"] == chunk_id:
                        candidates.append({**r, "score": score})
                        break
            # fall through to reranker below
        else:
            # Pure cosine search
            scored = []
            for r in records:
                sim = compute_similarity(q_emb, r["embedding"])
                scored.append({**r, "score": sim})
            scored.sort(key=lambda x: x["score"], reverse=True)
            candidates = scored[: top_k * 4]

        return self._reranker.rerank(query, candidates, top_k)

    # ------------------------------------------------------------------
    # FAISS index management
    # ------------------------------------------------------------------

    def _rebuild_faiss(self) -> None:
        """Rebuild FAISS index from all currently stored records."""
        records = self._all_records()
        if not records:
            return
        fi = FaissIndex(dim=self._dim)
        vectors = [r["embedding"] for r in records]
        ids = [r["id"] for r in records]
        fi.build(vectors, ids)
        self._faiss_index = fi

    def _all_records(self) -> list[dict[str, Any]]:
        """Return every stored record (in-memory or ChromaDB)."""
        if self._use_chroma and self._collection is not None:
            result = self._collection.get(include=["documents", "embeddings", "metadatas"])
            records = []
            for cid, content, emb, meta in zip(
                result["ids"],
                result["documents"],
                result["embeddings"],
                result["metadatas"],
            ):
                records.append({
                    "id": cid,
                    "content": content,
                    "embedding": list(emb),
                    "metadata": meta or {},
                })
            return records
        return list(self._store)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_documents(self, docs: list[Document]) -> None:
        """
        Embed each document's content and store it.

        For ChromaDB: use collection.add(ids=[...], documents=[...], embeddings=[...])
        For in-memory: append dicts to self._store
        """
        # TODO: embed each doc and add to store
        if not docs:
            return

        records = [self._make_record(doc) for doc in docs]

        if self._use_chroma and self._collection is not None:
            self._collection.add(
                ids=[r["id"] for r in records],
                documents=[r["content"] for r in records],
                embeddings=[r["embedding"] for r in records],
                metadatas=[r["metadata"] for r in records],
            )
        else:
            self._store.extend(records)

        # Rebuild FAISS after new data arrives
        self._rebuild_faiss()

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Find the top_k most similar documents to query.

        Uses FAISS ANN (IVF-PQ or HNSW-PQ) for retrieval, then
        re-ranks the shortlist with a cross-encoder reranker.

        For in-memory: compute dot product of query embedding vs all stored embeddings.
        """
        # TODO: embed query, compute similarities, return top_k
        records = self._all_records()
        results = self._search_records(query, records, top_k)
        results.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return results
    

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        # TODO
        if self._use_chroma and self._collection is not None:
            return self._collection.count()
        return len(self._store)

    def search_with_filter(
        self,
        query: str,
        top_k: int = 3,
        metadata_filter: dict | None = None,
    ) -> list[dict]:
        """
        Search with optional metadata pre-filtering.

        First filter stored chunks by metadata_filter, then run similarity search.
        """
        # TODO: filter by metadata, then search among filtered chunks
        records = self._all_records()

        if metadata_filter:
            filtered = [
                r for r in records
                if all(r["metadata"].get(k) == v for k, v in metadata_filter.items())
            ]
        else:
            filtered = records

        return self._search_records(query, filtered, top_k)

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.

        Returns True if any chunks were removed, False otherwise.
        """
        # TODO: remove all stored chunks where metadata['doc_id'] == doc_id
        if self._use_chroma and self._collection is not None:
            result = self._collection.get(
                where={"doc_id": doc_id},
                include=["documents"],
            )
            ids_to_delete = result.get("ids", [])
            if ids_to_delete:
                self._collection.delete(ids=ids_to_delete)
                self._rebuild_faiss()
                return True
            return False
        else:
            before = len(self._store)
            self._store = [
                r for r in self._store if r["metadata"].get("doc_id") != doc_id
            ]
            removed = len(self._store) < before
            if removed:
                self._rebuild_faiss()
            return removed

    # ------------------------------------------------------------------
    # File ingestion helpers
    # ------------------------------------------------------------------

    def ingest_folder(
        self,
        folder: str | Path,
        glob_patterns: tuple[str, ...] = ("**/*.txt", "**/*.md"),
        chunk_size: int = 400,
    ) -> int:
        """
        Read all .txt and .md files in *folder*, chunk them with
        RecursiveChunker and add to the store.

        Returns the total number of chunks ingested.
        """
        folder = Path(folder)
        chunker = RecursiveChunker(chunk_size=chunk_size)
        total = 0

        for pattern in glob_patterns:
            for file_path in folder.glob(pattern):
                try:
                    text = file_path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue

                chunks = chunker.chunk(text)
                docs = [
                    Document(
                        id=f"{file_path.stem}_{i}_{uuid.uuid4().hex[:6]}",
                        content=chunk,
                        metadata={
                            "source": str(file_path),
                            "file_name": file_path.name,
                            "chunk_index": i,
                        },
                    )
                    for i, chunk in enumerate(chunks)
                ]
                self.add_documents(docs)
                total += len(docs)

        return total
