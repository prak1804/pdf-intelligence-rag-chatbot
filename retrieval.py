"""Hybrid retrieval: ChromaDB vector search + BM25, merged with Reciprocal Rank Fusion."""

from __future__ import annotations

import hashlib
import os
import re
import uuid
import weakref
from collections import OrderedDict
from dataclasses import dataclass

import chromadb
import numpy as np
from chromadb.config import Settings
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from document_processor import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    Chunk,
    Document,
    chunk_document,
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TOP_K = 5
RRF_K = 60  # constant from the original RRF paper (Cormack et al., 2009)
CANDIDATES = 30  # how many results each search contributes to the fusion
MIN_SIMILARITY = 0.15  # below this cosine similarity a passage is treated as unrelated
NEAR_DUPLICATE = 0.9  # word overlap at which two chunks of one document count as the same

STOPWORDS = frozenset(
    "a about an and any are as at be been but by can could did do does for from had has have "
    "how i if in into is it its me my of on or our should so such than that the their them then "
    "there these they this those to was we were what when where which while who whom why will "
    "with would you your".split()
)


class Embedder:
    """all-MiniLM-L6-v2 plus a bounded cache, so unchanged text is never embedded twice."""

    def __init__(self, model_name: str | None = None, cache_size: int = 20_000):
        # EMBEDDING_MODEL_PATH allows a local copy of the model on offline machines.
        name = model_name or os.getenv("EMBEDDING_MODEL_PATH") or EMBEDDING_MODEL
        self.model = SentenceTransformer(name, device="cpu")
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.cache_size = cache_size
        self.computed = 0  # number of texts that really went through the model

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one unit-length 384-dimensional vector per text."""
        keys = [hashlib.sha256(t.encode("utf-8", "replace")).hexdigest() for t in texts]
        found = {k: self.cache[k] for k in keys if k in self.cache}
        missing = {k: t for k, t in zip(keys, texts) if k not in found}
        if missing:
            vectors = self.model.encode(
                list(missing.values()),
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            self.computed += len(missing)
            found.update(zip(missing, vectors))
            self.cache.update((k, found[k]) for k in missing)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return np.array([found[k] for k in keys])


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity (semantic), BM25 score (keyword) or RRF score (hybrid)
    semantic_rank: int | None = None
    keyword_rank: int | None = None


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers without stopwords. "28.4" stays one token."""
    words = re.findall(r"\d+(?:[.,]\d+)+|\w+", text.lower())
    return [w for w in words if w not in STOPWORDS]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Merge ranked ID lists: score(d) = sum over lists of 1 / (k + rank of d).

    Only ranks are used, so cosine similarities and BM25 scores never have to be
    put on a common scale.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


class DocumentIndex:
    """All documents of one user session, searchable by meaning and by keyword.

    Each index owns a separate in-memory Chroma collection, so visitors of the
    public app can never retrieve each other's documents.
    """

    def __init__(
        self,
        embedder: Embedder,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ):
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, Chunk] = {}
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []
        self._bm25_tokens: list[set[str]] = []

        client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
        name = f"session-{uuid.uuid4().hex}"
        self.collection = client.create_collection(
            name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None
        )
        # Free the vectors when the session that owns this index ends.
        weakref.finalize(self, _drop_collection, client, name)

    # --- managing documents -------------------------------------------------

    def add(self, document: Document) -> bool:
        """Chunk, embed and store a document. Returns False if it is already indexed."""
        if document.doc_id in self.documents:
            return False
        document.filename = self._unique_filename(document.filename)
        chunks = chunk_document(document, self.chunk_size, self.chunk_overlap)
        vectors = self.embedder.embed([c.text for c in chunks])
        for start in range(0, len(chunks), 1000):  # Chroma limits the size of one insert
            batch = chunks[start : start + 1000]
            self.collection.add(
                ids=[c.chunk_id for c in batch],
                embeddings=vectors[start : start + 1000],
                documents=[c.text for c in batch],
                metadatas=[
                    {"doc_id": c.doc_id, "filename": c.filename, "page": c.page} for c in batch
                ],
            )
        self.documents[document.doc_id] = document
        self.chunks.update((c.chunk_id, c) for c in chunks)
        self._rebuild_bm25()
        return True

    def remove(self, doc_id: str) -> None:
        if self.documents.pop(doc_id, None) is None:
            return
        self.collection.delete(where={"doc_id": doc_id})
        self.chunks = {i: c for i, c in self.chunks.items() if c.doc_id != doc_id}
        self._rebuild_bm25()

    def rechunk(self, chunk_size: int, chunk_overlap: int) -> None:
        """Rebuild the index with new chunk settings from the already extracted pages."""
        documents = list(self.documents.values())
        for document in documents:
            self.remove(document.doc_id)
        self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap
        for document in documents:
            self.add(document)

    def _unique_filename(self, filename: str) -> str:
        """Two different PDFs may share a name; number them so citations stay clear."""
        taken = {d.filename for d in self.documents.values()}
        stem, candidate, number = filename[:-4], filename, 2
        while candidate in taken:
            candidate, number = f"{stem} ({number}).pdf", number + 1
        return candidate

    def _rebuild_bm25(self) -> None:
        # BM25 depends on corpus-wide word statistics, so it is rebuilt on every
        # change. This takes milliseconds for a few thousand chunks.
        self._bm25_ids = list(self.chunks)
        tokens = [tokenize(self.chunks[i].text) for i in self._bm25_ids]
        self._bm25_tokens = [set(t) for t in tokens]
        self._bm25 = BM25Okapi(tokens) if any(tokens) else None

    # --- searching ----------------------------------------------------------

    def semantic_search(self, query: str, limit: int = CANDIDATES) -> list[SearchResult]:
        """Nearest chunks by cosine similarity of their embeddings."""
        if not self.chunks or not query.strip():
            return []
        response = self.collection.query(
            query_embeddings=self.embedder.embed([query]),
            n_results=min(limit, len(self.chunks)),
            include=["distances"],
        )
        pairs = zip(response["ids"][0], response["distances"][0])
        # Chroma returns cosine distance, which is 1 - cosine similarity.
        hits = [(i, 1.0 - d) for i, d in pairs if 1.0 - d >= MIN_SIMILARITY]
        return [
            SearchResult(self.chunks[i], score, semantic_rank=rank)
            for rank, (i, score) in enumerate(hits, start=1)
        ]

    def keyword_search(self, query: str, limit: int = CANDIDATES) -> list[SearchResult]:
        """Best chunks by BM25 among those that share at least one query word."""
        terms = tokenize(query)
        if self._bm25 is None or not terms:
            return []
        scores = self._bm25.get_scores(terms)
        matching = [n for n, words in enumerate(self._bm25_tokens) if words.intersection(terms)]
        matching.sort(key=lambda n: -scores[n])
        return [
            SearchResult(self.chunks[self._bm25_ids[n]], float(scores[n]), keyword_rank=rank)
            for rank, n in enumerate(matching[:limit], start=1)
        ]

    def search(
        self, query: str, top_k: int = DEFAULT_TOP_K, mode: str = "hybrid"
    ) -> list[SearchResult]:
        """Return the top_k chunks. mode is "hybrid", "semantic" or "keyword"."""
        limit = max(CANDIDATES, 3 * top_k)
        if mode == "semantic":
            ranked = self.semantic_search(query, limit)
        elif mode == "keyword":
            ranked = self.keyword_search(query, limit)
        elif mode == "hybrid":
            semantic = {r.chunk.chunk_id: r for r in self.semantic_search(query, limit)}
            keyword = {r.chunk.chunk_id: r for r in self.keyword_search(query, limit)}
            ranked = [
                SearchResult(
                    self.chunks[i],
                    score,
                    semantic_rank=semantic[i].semantic_rank if i in semantic else None,
                    keyword_rank=keyword[i].keyword_rank if i in keyword else None,
                )
                for i, score in reciprocal_rank_fusion([list(semantic), list(keyword)])
            ]
        else:
            raise ValueError(f"unknown search mode: {mode}")
        return _drop_near_duplicates(ranked)[:top_k]


def _drop_near_duplicates(results: list[SearchResult]) -> list[SearchResult]:
    """Drop repeated passages, such as a header chunk that recurs on every page.

    Equal text in two different documents is kept: both are valid sources.
    """
    kept: list[tuple[SearchResult, set[str]]] = []
    for result in results:
        words = set(tokenize(result.chunk.text))
        if not any(
            other.chunk.doc_id == result.chunk.doc_id
            and len(words & other_words) >= NEAR_DUPLICATE * max(1, len(words | other_words))
            for other, other_words in kept
        ):
            kept.append((result, words))
    return [result for result, _ in kept]


def _drop_collection(client, name: str) -> None:
    try:
        client.delete_collection(name)
    except Exception:
        pass  # the interpreter is shutting down or the collection is already gone
