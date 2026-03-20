"""
Vector Store Abstraction
Supports: pinecone | weaviate | pgvector | memory (TF-IDF demo mode)

Set VECTOR_STORE_BACKEND in .env to choose backend.
"""
import math
import logging
import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Optional

log = logging.getLogger(__name__)


# ─── ABSTRACT BASE ────────────────────────────────────────────────────────────

class VectorStoreBase(ABC):
    @abstractmethod
    def upsert(self, id: str, vector: list[float], metadata: dict) -> None: ...
    @abstractmethod
    def query(self, vector: list[float], top_k: int = 5, filter: Optional[dict] = None) -> list[dict]: ...
    @abstractmethod
    def get_all_vectors(self) -> list[dict]: ...
    @abstractmethod
    def delete(self, id: str) -> None: ...


# ─── IN-MEMORY TF-IDF (demo mode — no API keys) ──────────────────────────────

STOP = {
    "the","a","an","is","it","in","on","at","to","of","and","or","but","for",
    "with","was","were","are","be","been","has","have","had","by","from","as",
    "this","that","not","all","when","after","before","its","their","our",
    "your","which","who","how","what","where","also","during","very","get",
    "gets","can","will","does","did","its","would","could","should",
}

def _tokenize(text: str) -> list[str]:
    return [t for t in re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()
            if len(t) > 2 and t not in STOP]

def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)

def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class InMemoryTfIdfStore(VectorStoreBase):
    """
    TF-IDF in-memory store. No API keys needed. Pre-loaded with dummy bugs.
    Perfect for local development and demos.
    """
    def __init__(self):
        self._docs: list[dict] = []     # [{id, vector, metadata}]
        self._vocab: dict = {}
        self._idf: dict = {}

    def _build_vocab(self):
        corpus = [_tokenize(d["metadata"].get("embed_text","")) for d in self._docs]
        all_terms = set(t for tokens in corpus for t in tokens)
        self._vocab = {t: i for i, t in enumerate(sorted(all_terms))}
        N = len(corpus)
        df = Counter()
        for tokens in corpus:
            for t in set(tokens):
                df[t] += 1
        self._idf = {t: math.log((N+1)/(df[t]+1))+1 for t in self._vocab}

    def _tfidf(self, tokens: list[str]) -> list[float]:
        if not self._vocab:
            return []
        tf = Counter(tokens)
        total = len(tokens) or 1
        vec = [0.0] * len(self._vocab)
        for t, c in tf.items():
            if t in self._vocab:
                vec[self._vocab[t]] = (c/total) * self._idf.get(t, 1.0)
        return _normalize(vec)

    def embed_text(self, text: str) -> list[float]:
        return self._tfidf(_tokenize(text))

    def upsert(self, id: str, vector: list[float], metadata: dict) -> None:
        for doc in self._docs:
            if doc["id"] == id:
                doc["vector"] = vector
                doc["metadata"] = metadata
                return
        self._docs.append({"id": id, "vector": vector, "metadata": metadata})
        self._build_vocab()
        # Re-compute all vectors after vocab update
        for doc in self._docs:
            doc["vector"] = self._tfidf(_tokenize(doc["metadata"].get("embed_text", "")))

    def query(self, vector: list[float], top_k: int = 5, filter: Optional[dict] = None) -> list[dict]:
        scores = []
        for doc in self._docs:
            if not doc["vector"]:
                continue
            score = _cosine(vector, doc["vector"])
            scores.append((score, doc))
        scores.sort(key=lambda x: x[0], reverse=True)
        return [{"id": d["id"], "score": s, "metadata": d["metadata"]} for s, d in scores[:top_k]]

    def get_all_vectors(self) -> list[dict]:
        return [{"id": d["id"], "vector": d["vector"], "metadata": d["metadata"]} for d in self._docs]

    def delete(self, id: str) -> None:
        self._docs = [d for d in self._docs if d["id"] != id]

    def load_dummy_data(self):
        """Pre-load the 20 dummy bugs for demo/development."""
        from src.dummy_data import DUMMY_BUGS
        for bug in DUMMY_BUGS:
            embed_text = " ".join([
                bug["summary"], bug["summary"],
                bug.get("rca", ""), bug.get("fix_summary", ""),
                " ".join(bug.get("top_comments", [])),
                " ".join(bug.get("labels", [])),
                bug.get("component", ""),
            ])
            metadata = {**bug, "embed_text": embed_text}
            self._docs.append({"id": bug["key"], "vector": [], "metadata": metadata})
        self._build_vocab()
        for doc in self._docs:
            doc["vector"] = self._tfidf(_tokenize(doc["metadata"].get("embed_text", "")))
        log.info(f"Loaded {len(self._docs)} dummy bugs | vocab: {len(self._vocab)} terms")


# ─── PINECONE ─────────────────────────────────────────────────────────────────

class PineconeStore(VectorStoreBase):
    """Pinecone managed vector DB. Free tier: 1 index, 100K vectors."""
    def __init__(self):
        from pinecone import Pinecone
        from src.config import settings
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index = pc.Index(settings.PINECONE_INDEX_NAME)

    def upsert(self, id: str, vector: list[float], metadata: dict) -> None:
        safe = {k: v if isinstance(v, (str,int,float,bool)) else (str(v) if v else "") for k,v in metadata.items()}
        self.index.upsert(vectors=[(id, vector, safe)])

    def query(self, vector: list[float], top_k: int = 5, filter: Optional[dict] = None) -> list[dict]:
        kwargs = {"vector": vector, "top_k": top_k, "include_metadata": True}
        if filter: kwargs["filter"] = filter
        resp = self.index.query(**kwargs)
        return [{"id": m.id, "score": m.score, "metadata": m.metadata} for m in resp.matches]

    def get_all_vectors(self) -> list[dict]:
        try:
            ids = [v.id for v in self.index.list(limit=10_000)]
            fetched = self.index.fetch(ids=ids)
            return [{"id": k, "vector": v.values, "metadata": v.metadata} for k, v in fetched.vectors.items()]
        except Exception:
            return []

    def delete(self, id: str) -> None:
        self.index.delete(ids=[id])


# ─── PGVECTOR ─────────────────────────────────────────────────────────────────

class PgVectorStore(VectorStoreBase):
    """PostgreSQL with pgvector extension. Best if you already run Postgres."""
    def __init__(self):
        import psycopg2
        from pgvector.psycopg2 import register_vector
        from src.config import settings
        self.conn = psycopg2.connect(settings.POSTGRES_DSN)
        register_vector(self.conn)
        self._ensure_table()

    def _ensure_table(self):
        with self.conn.cursor() as cur:
            cur.execute("""
                CREATE EXTENSION IF NOT EXISTS vector;
                CREATE TABLE IF NOT EXISTS bug_vectors (
                    id TEXT PRIMARY KEY, vector vector(1536),
                    metadata JSONB, created_at TIMESTAMP DEFAULT NOW()
                );
                CREATE INDEX IF NOT EXISTS bug_vec_idx ON bug_vectors
                    USING ivfflat (vector vector_cosine_ops) WITH (lists=50);
            """)
        self.conn.commit()

    def upsert(self, id: str, vector: list[float], metadata: dict) -> None:
        import json, numpy as np
        with self.conn.cursor() as cur:
            cur.execute("""
                INSERT INTO bug_vectors (id, vector, metadata) VALUES (%s, %s, %s)
                ON CONFLICT (id) DO UPDATE SET vector=EXCLUDED.vector, metadata=EXCLUDED.metadata
            """, (id, np.array(vector), json.dumps(metadata)))
        self.conn.commit()

    def query(self, vector: list[float], top_k: int = 5, filter: Optional[dict] = None) -> list[dict]:
        import numpy as np
        with self.conn.cursor() as cur:
            cur.execute("""
                SELECT id, metadata, 1-(vector <=> %s::vector) AS score
                FROM bug_vectors ORDER BY vector <=> %s::vector LIMIT %s
            """, (np.array(vector), np.array(vector), top_k))
            rows = cur.fetchall()
        return [{"id": r[0], "score": float(r[2]), "metadata": r[1]} for r in rows]

    def get_all_vectors(self) -> list[dict]:
        with self.conn.cursor() as cur:
            cur.execute("SELECT id, vector, metadata FROM bug_vectors")
            rows = cur.fetchall()
        return [{"id": r[0], "vector": list(r[1]), "metadata": r[2]} for r in rows]

    def delete(self, id: str) -> None:
        with self.conn.cursor() as cur:
            cur.execute("DELETE FROM bug_vectors WHERE id=%s", (id,))
        self.conn.commit()


# ─── FACTORY ──────────────────────────────────────────────────────────────────

_store_instance: Optional[VectorStoreBase] = None

def VectorStore() -> VectorStoreBase:
    """Singleton factory. Returns configured backend."""
    global _store_instance
    if _store_instance is not None:
        return _store_instance

    from src.config import settings
    backend = settings.VECTOR_STORE_BACKEND.lower()

    if backend == "memory":
        store = InMemoryTfIdfStore()
        store.load_dummy_data()
        _store_instance = store
    elif backend == "pinecone":
        _store_instance = PineconeStore()
    elif backend == "pgvector":
        _store_instance = PgVectorStore()
    else:
        raise ValueError(f"Unknown VECTOR_STORE_BACKEND: '{backend}'. Choose: memory | pinecone | pgvector")

    return _store_instance
