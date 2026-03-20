"""
Query Engine
Semantic cache → embed → top-K search → confidence tier → template or LLM → cache.
"""
import hashlib
import logging
import time
import math
import re
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger(__name__)


@dataclass
class QueryResult:
    found: bool
    confidence: int
    confidence_label: str
    title: str
    answer: str
    bug_key: Optional[str]
    release: Optional[str]
    severity: Optional[str]
    component: Optional[str]
    root_cause: Optional[str]
    fix_summary: Optional[str]
    related_bugs: list[dict] = field(default_factory=list)
    recurrence: list[dict] = field(default_factory=list)
    source: str = "template"
    latency_ms: int = 0


# ─── SEMANTIC CACHE ───────────────────────────────────────────────────────────

class SemanticCache:
    def __init__(self, threshold: float = 0.95, max_size: int = 500):
        self.threshold = threshold
        self._exact: dict = {}
        self._semantic: list = []
        self._max = max_size

    def get(self, query: str, vector: Optional[list] = None) -> Optional[QueryResult]:
        key = _hash(query)
        if key in self._exact:
            return self._exact[key]
        if vector:
            for e in self._semantic:
                if _cosine(vector, e["vector"]) >= self.threshold:
                    return e["result"]
        return None

    def put(self, query: str, vector: list, result: QueryResult):
        self._exact[_hash(query)] = result
        if len(self._semantic) >= self._max:
            self._semantic.pop(0)
        self._semantic.append({"vector": vector, "result": result})

    def clear(self):
        self._exact.clear()
        self._semantic.clear()


_cache = None

def _get_cache():
    global _cache
    if _cache is None:
        from src.config import settings
        _cache = SemanticCache(settings.CACHE_SIMILARITY_THRESHOLD, settings.CACHE_MAX_SIZE)
    return _cache


# ─── QUERY ENGINE ─────────────────────────────────────────────────────────────

class QueryEngine:
    def __init__(self):
        from src.search.vector_store import VectorStore
        self.store = VectorStore()
        self._is_memory = hasattr(self.store, 'embed_text')

    def _embed_query(self, query: str) -> list[float]:
        """Embed using TF-IDF (memory mode) or OpenAI (production mode)."""
        if self._is_memory:
            return self.store.embed_text(query)
        from openai import OpenAI
        from src.config import settings
        client = OpenAI(api_key=settings.OPENAI_API_KEY)
        resp = client.embeddings.create(model=settings.EMBEDDING_MODEL, input=[query])
        return resp.data[0].embedding

    def query(self, question: str) -> QueryResult:
        from src.config import settings
        from src.ingest.cluster_detector import get_cluster_members, format_recurrence_context

        t0 = time.time()
        cache = _get_cache()

        # L1: exact cache
        cached = cache.get(question)
        if cached:
            cached.source = "cache"
            cached.latency_ms = int((time.time()-t0)*1000)
            return cached

        # Embed query
        qvec = self._embed_query(question)

        # L2: semantic cache
        cached = cache.get(question, qvec)
        if cached:
            cached.source = "cache"
            cached.latency_ms = int((time.time()-t0)*1000)
            return cached

        # Vector search
        matches = self.store.query(qvec, top_k=7)
        if not matches:
            result = _not_found()
            result.latency_ms = int((time.time()-t0)*1000)
            return result

        top = matches[0]
        top_score = top["score"]

        # Scale score differently for memory (TF-IDF) vs production (cosine)
        is_memory = self._is_memory
        high_thresh = 0.30 if is_memory else settings.HIGH_CONFIDENCE_THRESHOLD
        low_thresh = 0.08 if is_memory else settings.LOW_CONFIDENCE_THRESHOLD
        amb_gap = 0.04 if is_memory else settings.AMBIGUITY_GAP

        # Recurrence cluster
        cluster_members = []
        cluster_id = top["metadata"].get("cluster_id")
        if cluster_id:
            all_meta = [v["metadata"] for v in self.store.get_all_vectors()]
            cluster_members = get_cluster_members(cluster_id, all_meta)
            cluster_members = [m for m in cluster_members if m.get("key") != top["metadata"].get("key")]

        scores = [m["score"] for m in matches[:3]]
        is_ambiguous = len(scores) >= 2 and (scores[0] - scores[1]) < amb_gap

        if top_score >= high_thresh and not is_ambiguous and not cluster_members:
            result = _template_result(top, matches[1:3], is_memory)
            result.source = "template"
        elif top_score >= low_thresh:
            if settings.ANTHROPIC_API_KEY and not is_memory:
                result = _llm_result(question, matches[:5], format_recurrence_context(cluster_members))
                result.source = "llm"
            else:
                result = _template_result(top, matches[1:3], is_memory)
                result.source = "template"
        else:
            result = _not_found()
            result.source = "not_found"

        result.recurrence = [
            {"key": m.get("key"), "date": (m.get("created",""))[:10],
             "release": ", ".join(m.get("fix_versions") or []), "rca": (m.get("rca",""))[:200]}
            for m in cluster_members
        ]
        result.latency_ms = int((time.time()-t0)*1000)
        cache.put(question, qvec, result)
        return result


def _template_result(top: dict, related: list, is_memory: bool) -> QueryResult:
    meta = top["metadata"]
    score = top["score"]
    conf = min(97, int(score * (300 if is_memory else 100)))
    fix_versions = meta.get("fix_versions") or []
    answer = (f"This is a known issue. {meta.get('rca','Root cause recorded in bug tracker.')} "
              f"Fixed in {', '.join(fix_versions) if fix_versions else 'an earlier release'}.")
    return QueryResult(
        found=True, confidence=conf, confidence_label=_conf_label(score, is_memory),
        title=meta.get("summary","Known defect"), answer=answer,
        bug_key=meta.get("key"), release=", ".join(fix_versions) if fix_versions else None,
        severity=meta.get("severity"), component=meta.get("component"),
        root_cause=meta.get("rca"), fix_summary=meta.get("fix_summary"),
        related_bugs=[{"key": r["metadata"].get("key"), "title": r["metadata"].get("summary",""), "score": int(r["score"]*100)} for r in related],
    )


def _llm_result(question: str, matches: list, cluster_context: str = "") -> QueryResult:
    import anthropic, json
    from src.config import settings
    context = "\n\n".join([
        f"[{i+1}] {m['metadata'].get('key')} (sim:{m['score']:.0%})\n"
        f"Summary: {m['metadata'].get('summary')}\nRCA: {m['metadata'].get('rca','')}\n"
        f"Fix: {m['metadata'].get('fix_summary','')}\nRelease: {', '.join(m['metadata'].get('fix_versions') or [])}"
        for i, m in enumerate(matches)
    ])
    if cluster_context:
        context = cluster_context + "\n\n" + context
    system = ('You are Bug Detective. Return ONLY valid JSON: {"found":bool,"confidence":0-100,'
              '"title":"string","answer":"string","bugKey":"string|null","release":"string|null",'
              '"severity":"string|null","component":"string|null","rootCause":"string|null",'
              '"fix":"string|null","relatedBugs":[{"key":"string","title":"string"}]}')
    try:
        client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        resp = client.messages.create(
            model=settings.CLAUDE_MODEL, max_tokens=600, system=system,
            messages=[{"role":"user","content":f"Question: {question}\n\nContext:\n{context}"}],
        )
        data = json.loads(resp.content[0].text.replace("```json","").replace("```","").strip())
        return QueryResult(
            found=data.get("found",False), confidence=data.get("confidence",50),
            confidence_label="High confidence" if data.get("confidence",0)>=80 else "Possible match",
            title=data.get("title",""), answer=data.get("answer",""),
            bug_key=data.get("bugKey"), release=data.get("release"),
            severity=data.get("severity"), component=data.get("component"),
            root_cause=data.get("rootCause"), fix_summary=data.get("fix"),
            related_bugs=data.get("relatedBugs",[]),
        )
    except Exception as e:
        log.error(f"LLM synthesis failed: {e}")
        return _template_result(matches[0], matches[1:3], False)


def _not_found() -> QueryResult:
    return QueryResult(
        found=False, confidence=0, confidence_label="No match",
        title="No matching defect found",
        answer="No past defect closely matches this description. This may be a new issue. Consider opening a Jira bug with full reproduction steps, logs, and environment details.",
        bug_key=None, release=None, severity=None, component=None, root_cause=None, fix_summary=None,
    )

def _conf_label(score: float, is_memory: bool) -> str:
    high = 0.30 if is_memory else 0.92
    mid = 0.08 if is_memory else 0.65
    if score >= high: return "High confidence"
    if score >= mid: return "Possible match — verify"
    return "No match"

def _hash(q: str) -> str:
    return hashlib.sha256(q.lower().strip().encode()).hexdigest()[:16]

def _cosine(a, b):
    dot = sum(x*y for x,y in zip(a,b))
    na = math.sqrt(sum(x*x for x in a)) or 1.0
    nb = math.sqrt(sum(x*x for x in b)) or 1.0
    return dot/(na*nb)
