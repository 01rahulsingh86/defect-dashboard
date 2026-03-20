"""
Test Suite — ProdOps Command Center
Run: pytest tests/ -v
"""
import pytest
from src.ingest.comment_scorer import score_comment, filter_comments
from src.ingest.enricher import needs_synthesis
from src.ingest.cluster_detector import cosine_similarity, find_recurrence_cluster
from src.search.vector_store import InMemoryTfIdfStore


class TestCommentScorer:
    def test_rejects_generic_short(self):
        assert score_comment("working on it") == 0
        assert score_comment("will update") == 0
        assert score_comment("noted") == 0

    def test_rejects_too_short(self):
        assert score_comment("investigating the issue") == 0

    def test_stack_trace_scores_10(self):
        assert score_comment("NullPointerException at AuthMiddleware.java line 47 caused by missing null check in session token validation logic") == 10

    def test_fix_keyword_scores_8(self):
        assert score_comment("Fixed by PR #2341 which adds a 30-second buffer to the token refresh trigger in the authentication middleware service") == 8

    def test_error_code_scores_6(self):
        assert score_comment("The service is returning HTTP 401 Unauthorized after the SSO handshake completes successfully with the identity provider") == 6

    def test_filter_returns_top_n(self):
        scored = [
            (10, "Stack trace here is very detailed and long enough to qualify as signal"),
            (8, "Fixed by merged PR with detailed explanation of root cause of the issue"),
            (2, "Some generic comment that is at least twenty words long enough to pass"),
            (0, "short"),
        ]
        result = filter_comments(scored, top_n=2, min_score=2)
        assert len(result) == 2
        assert "Stack trace" in result[0]


class TestEnricher:
    def test_none_needs_synthesis(self):
        assert needs_synthesis(None) is True

    def test_empty_needs_synthesis(self):
        assert needs_synthesis("") is True

    def test_generic_needs_synthesis(self):
        assert needs_synthesis("code fix") is True
        assert needs_synthesis("fixed") is True

    def test_short_needs_synthesis(self):
        assert needs_synthesis("Auth service bug fixed") is True

    def test_good_rca_ok(self):
        rca = ("Session token expiry check had an off-by-one error causing "
               "tokens to be invalidated 30 seconds before actual expiry. "
               "Fixed by adding buffer to the refresh trigger.")
        assert needs_synthesis(rca) is False


class TestClusterDetector:
    def test_cosine_identical(self):
        v = [1.0, 0.0, 0.0]
        assert cosine_similarity(v, v) == pytest.approx(1.0)

    def test_cosine_orthogonal(self):
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

    def test_no_cluster_below_threshold(self):
        new_vec = [1.0, 0.0, 0.0]
        existing = [{"id": "BUG-1", "vector": [0.0, 1.0, 0.0], "metadata": {}}]
        assert find_recurrence_cluster(new_vec, existing, threshold=0.90) is None

    def test_creates_cluster_above_threshold(self):
        new_vec = [1.0, 0.001, 0.0]
        existing = [{"id": "BUG-1", "vector": [1.0, 0.0, 0.0], "metadata": {"cluster_id": None}}]
        result = find_recurrence_cluster(new_vec, existing, threshold=0.90)
        assert result == "cluster_BUG-1"

    def test_joins_existing_cluster(self):
        new_vec = [1.0, 0.001, 0.0]
        existing = [{"id": "BUG-1", "vector": [1.0, 0.0, 0.0], "metadata": {"cluster_id": "cluster_BUG-1"}}]
        result = find_recurrence_cluster(new_vec, existing, threshold=0.90)
        assert result == "cluster_BUG-1"


class TestInMemoryStore:
    def setup_method(self):
        self.store = InMemoryTfIdfStore()
        self.store.load_dummy_data()

    def test_loads_dummy_bugs(self):
        assert len(self.store._docs) == 20

    def test_builds_vocab(self):
        assert len(self.store._vocab) > 100

    def test_query_sso_returns_auth_bug(self):
        qvec = self.store.embed_text("users getting 401 error after SSO login")
        results = self.store.query(qvec, top_k=3)
        assert len(results) > 0
        keys = [r["id"] for r in results]
        assert "BUG-1001" in keys

    def test_query_payment_returns_payment_bug(self):
        qvec = self.store.embed_text("checkout failing with null pointer digital items")
        results = self.store.query(qvec, top_k=3)
        assert len(results) > 0
        keys = [r["id"] for r in results]
        assert "BUG-2001" in keys

    def test_query_duplicate_charges(self):
        qvec = self.store.embed_text("customers being charged twice on payment retry")
        results = self.store.query(qvec, top_k=3)
        keys = [r["id"] for r in results]
        assert "BUG-2034" in keys


class TestQueryEngine:
    def setup_method(self):
        from src.search.query_engine import QueryEngine
        self.engine = QueryEngine()

    def test_sso_query(self):
        result = self.engine.query("users getting 401 after SSO login")
        assert result.found is True
        assert result.bug_key == "BUG-1001"

    def test_mfa_query(self):
        result = self.engine.query("MFA codes being rejected when correct")
        assert result.found is True
        assert result.bug_key == "BUG-1045"

    def test_no_match(self):
        result = self.engine.query("quantum entanglement measurement collapse")
        assert result.found is False

    def test_result_has_rca(self):
        result = self.engine.query("checkout null pointer digital items")
        assert result.found is True
        assert result.root_cause is not None
        assert len(result.root_cause) > 20

    def test_cache_works(self):
        q = "duplicate payment charges on retry"
        r1 = self.engine.query(q)
        r2 = self.engine.query(q)
        assert r2.source == "cache"
        assert r1.bug_key == r2.bug_key
