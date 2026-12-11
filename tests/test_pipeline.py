"""Pytest verification suite for hybrid-rag-mcp-eval core foundation."""

from __future__ import annotations

import asyncio
import json
import pickle
import sqlite3
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.client import MCPReactAgent, evaluate_refusal
from agent.llm_provider import LLMResponse, OllamaProvider, detect_qwen_4b_model
from eval.run_ab_eval import (
    compute_faithfulness,
    compute_mrr_at_k,
    compute_ndcg_at_k,
    compute_recall_at_k,
    compute_reference_overlap,
)
from eval.stats_test import (
    compute_ab_summary,
    evaluate_paired_metric,
    paired_bootstrap_ci,
    paired_wilcoxon_test,
    plot_ab_comparison,
)
from ingestion.build_index import (
    BM25_INDEX_PATH,
    CORPUS_PATH,
    DB_PATH,
    EVAL_PATH,
    FAISS_INDEX_PATH,
)
from mcp_server.server import (
    get_document_chunk,
    hybrid_search,
    mcp,
    sql_query,
    validate_readonly_sql,
)
from retrieval.dense import DenseRetriever, load_corpus_documents
from retrieval.hybrid_rrf import (
    HybridRRFRetriever,
    reciprocal_rank_fusion,
    tokenize_text,
)


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class TestDatasetIntegrity:
    """Verify corpus docs, SQLite tables, eval ground truth, and saved indices."""

    def test_corpus_docs_count_schema_and_domain_coverage(self) -> None:
        assert CORPUS_PATH.exists(), f"Missing corpus file: {CORPUS_PATH}"
        docs = load_corpus_documents(CORPUS_PATH)
        assert len(docs) == 60

        doc_ids = [doc["doc_id"] for doc in docs]
        assert len(set(doc_ids)) == 60

        for doc in docs:
            assert doc["doc_id"].startswith("doc_")
            assert isinstance(doc["title"], str) and doc["title"].strip()
            assert isinstance(doc["category"], str) and doc["category"].strip()
            assert isinstance(doc["tags"], list) and len(doc["tags"]) >= 1
            assert isinstance(doc["text"], str) and len(doc["text"]) >= 80

        combined_corpus = "\n".join(
            f"{doc['title']} {' '.join(doc['tags'])} {doc['text']}" for doc in docs
        )
        required_terms = [
            "ROW_NUMBER",
            "PARTITION BY",
            "ROWS BETWEEN",
            "LAG",
            "SRM",
            "CUPED",
            "OEC",
            "Twyman",
            "PR-AUC",
            "Asymmetric Focal Loss",
            "ERR_OOM_409",
            "HTTP_429_QUOTA",
        ]
        for term in required_terms:
            assert term in combined_corpus, f"Corpus missing required concept: {term}"

    def test_sqlite_database_tables_and_contents(self) -> None:
        assert DB_PATH.exists(), f"Missing SQLite DB: {DB_PATH}"
        conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            assert tables == {"experiments", "model_runs", "daily_kpis"}

            exp_count = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
            run_count = conn.execute("SELECT COUNT(*) FROM model_runs").fetchone()[0]
            kpi_count = conn.execute("SELECT COUNT(*) FROM daily_kpis").fetchone()[0]
            assert exp_count == 20
            assert run_count == 24
            assert kpi_count == 180

            srm_invalid = conn.execute(
                "SELECT COUNT(*) FROM experiments WHERE decision='invalidate_srm' AND srm_p_value < 0.001"
            ).fetchone()[0]
            assert srm_invalid >= 2

            error_codes = {
                row[0]
                for row in conn.execute(
                    "SELECT DISTINCT error_code FROM model_runs WHERE error_code IS NOT NULL"
                ).fetchall()
            }
            assert {"ERR_OOM_409", "HTTP_429_QUOTA"}.issubset(error_codes)

            segments = {
                row[0]
                for row in conn.execute("SELECT DISTINCT segment FROM daily_kpis").fetchall()
            }
            assert segments == {"web", "ios", "android"}
        finally:
            conn.close()

    def test_eval_questions_distribution_and_ground_truth(self) -> None:
        assert EVAL_PATH.exists(), f"Missing eval file: {EVAL_PATH}"
        questions = _load_jsonl(EVAL_PATH)
        assert len(questions) == 45

        corpus_ids = {doc["doc_id"] for doc in load_corpus_documents(CORPUS_PATH)}

        by_cat: dict[str, list[dict]] = {"doc_rag": [], "sql_metric": [], "unanswerable": []}
        for q in questions:
            assert q["category"] in by_cat
            by_cat[q["category"]].append(q)

        assert len(by_cat["doc_rag"]) == 30
        assert len(by_cat["sql_metric"]) == 8
        assert len(by_cat["unanswerable"]) == 7

        for q in by_cat["doc_rag"]:
            assert q["should_refuse"] is False
            assert len(q["gold_doc_ids"]) >= 1
            for doc_id in q["gold_doc_ids"]:
                assert doc_id in corpus_ids
            assert isinstance(q["reference_answer"], str) and q["reference_answer"].strip()

        for q in by_cat["sql_metric"]:
            assert q["should_refuse"] is False
            assert q["gold_doc_ids"] == []
            validate_readonly_sql(q["reference_sql"])
            res = sql_query(q["reference_sql"])
            assert res["rows"] == q["expected_result"]
            assert res["row_count"] >= 1

        for q in by_cat["unanswerable"]:
            assert q["should_refuse"] is True
            assert q["gold_doc_ids"] == []
            assert isinstance(q["reference_answer"], str) and q["reference_answer"].strip()

    def test_bm25_and_normalized_faiss_index_artifacts(self) -> None:
        assert BM25_INDEX_PATH.exists(), f"Missing BM25 artifact: {BM25_INDEX_PATH}"
        assert FAISS_INDEX_PATH.exists(), f"Missing FAISS artifact: {FAISS_INDEX_PATH}"

        with BM25_INDEX_PATH.open("rb") as handle:
            bm25_payload = pickle.load(handle)
        assert len(bm25_payload["doc_ids"]) == 60

        index = faiss.read_index(str(FAISS_INDEX_PATH))
        assert index.ntotal == 60
        assert index.d == 384
        assert index.metric_type == faiss.METRIC_INNER_PRODUCT

        vectors = index.reconstruct_n(0, index.ntotal)
        norms = np.linalg.norm(vectors, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)


class TestRetrievalAndRRF:
    """Verify RRF fusion math, dense control retrieval, and hybrid treatment retrieval."""

    def test_reciprocal_rank_fusion_exact_math(self) -> None:
        dense_ids = ["doc_a", "doc_b", "doc_c"]
        bm25_ids = ["doc_b", "doc_d", "doc_a"]

        fused = reciprocal_rank_fusion(dense_ids, bm25_ids, k=60)
        score_map = dict(fused)

        assert [doc_id for doc_id, _ in fused] == ["doc_b", "doc_a", "doc_d", "doc_c"]
        assert score_map["doc_b"] == pytest.approx(1.0 / 62 + 1.0 / 61)
        assert score_map["doc_a"] == pytest.approx(1.0 / 61 + 1.0 / 63)
        assert score_map["doc_d"] == pytest.approx(1.0 / 62)
        assert score_map["doc_c"] == pytest.approx(1.0 / 63)

    def test_reciprocal_rank_fusion_deduplicates_duplicate_ids(self) -> None:
        fused = reciprocal_rank_fusion(["doc_x", "doc_x", "doc_y"], ["doc_y"], k=60)
        score_map = dict(fused)
        assert score_map["doc_x"] == pytest.approx(1.0 / 61)
        assert score_map["doc_y"] == pytest.approx(1.0 / 62 + 1.0 / 61)

    def test_tokenize_text_preserves_error_codes_and_subtokens(self) -> None:
        tokens = tokenize_text("Investigate ERR_OOM_409 and HTTP_429_QUOTA with PR-AUC!")
        assert "err_oom_409" in tokens
        assert "http_429_quota" in tokens
        assert "pr-auc" in tokens
        assert {"oom", "409", "429", "quota", "pr", "auc"}.issubset(set(tokens))

    def test_dense_retriever_control_returns_top_k_tuples(self) -> None:
        retriever = DenseRetriever()
        results = retriever.search(
            "CUPED variance reduction pre-experiment covariate theta",
            top_k=5,
        )
        assert len(results) == 5
        for doc_id, score, text in results:
            assert isinstance(doc_id, str)
            assert isinstance(score, float)
            assert -1.01 <= score <= 1.01
            assert isinstance(text, str) and len(text) > 0

        scores = [item[1] for item in results]
        assert scores == sorted(scores, reverse=True)
        assert "doc_014" in [item[0] for item in results[:3]]

    def test_hybrid_rrf_retriever_beats_exact_code_and_semantic_queries(self) -> None:
        retriever = HybridRRFRetriever()

        oom_results = retriever.search("ERR_OOM_409 window sort batch size", top_k=5)
        assert len(oom_results) == 5
        assert oom_results[0][0] == "doc_039"

        quota_results = retriever.search("HTTP_429_QUOTA exponential backoff retry", top_k=5)
        assert quota_results[0][0] == "doc_040"

        focal_results = retriever.search(
            "Asymmetric Focal Loss gamma_plus gamma_minus PR-AUC",
            top_k=5,
        )
        top_ids = [item[0] for item in focal_results[:3]]
        assert "doc_028" in top_ids


class TestMCPServerAndSQLSecurity:
    """Verify strict read-only SQL enforcement and FastMCP analytics tools."""

    @pytest.mark.parametrize(
        "valid_sql",
        [
            "SELECT * FROM experiments LIMIT 5",
            "SELECT experiment_id, decision FROM experiments WHERE decision = 'ship';",
            (
                "WITH ranked AS ("
                "SELECT segment, kpi_date, revenue_usd, "
                "ROW_NUMBER() OVER (PARTITION BY segment ORDER BY revenue_usd DESC) AS rn "
                "FROM daily_kpis"
                ") SELECT segment, kpi_date, revenue_usd FROM ranked WHERE rn = 1"
            ),
            "SELECT run_id FROM model_runs WHERE error_code = 'DELETE_MOCK_LITERAL'",
            "/* safe analytical note */ SELECT COUNT(*) AS cnt FROM model_runs",
        ],
    )
    def test_validate_readonly_sql_allows_valid_queries(self, valid_sql: str) -> None:
        cleaned = validate_readonly_sql(valid_sql)
        assert isinstance(cleaned, str) and len(cleaned) > 0
        assert not cleaned.endswith(";")

    @pytest.mark.parametrize(
        "malicious_sql",
        [
            "INSERT INTO experiments (experiment_id) VALUES ('EVIL')",
            "UPDATE experiments SET decision = 'ship' WHERE experiment_id = 'EXP-007'",
            "DELETE FROM experiments WHERE experiment_id = 'EXP-001'",
            "DROP TABLE experiments",
            "ALTER TABLE experiments ADD COLUMN hacked TEXT",
            "PRAGMA table_info(experiments)",
            "ATTACH DATABASE ':memory:' AS injected",
            "DETACH DATABASE main",
            "VACUUM",
            "CREATE TABLE evil (id INTEGER)",
            "REPLACE INTO model_runs (run_id) VALUES ('X')",
            "SELECT * FROM experiments; DROP TABLE experiments",
            "SELECT 1; SELECT 2",
            "SELECT * FROM daily_kpis; DELETE FROM daily_kpis;",
            "/* bypass */ DROP TABLE model_runs",
            "-- comment\nUPDATE model_runs SET status = 'succeeded'",
            "WITH cte AS (SELECT 1) DELETE FROM experiments",
            "SELECT load_extension('evil.dll')",
            "",
            "   ",
            "SELECT 'unterminated string",
            "SELECT /* unterminated comment",
        ],
    )
    def test_validate_readonly_sql_and_sql_query_block_writes_and_injections(
        self,
        malicious_sql: str,
    ) -> None:
        with pytest.raises(ValueError):
            validate_readonly_sql(malicious_sql)

        with pytest.raises(ValueError):
            sql_query(malicious_sql)

    def test_sql_query_executes_window_analytics(self) -> None:
        result = sql_query(
            "WITH ranked AS ("
            "SELECT segment, kpi_date, revenue_usd, "
            "ROW_NUMBER() OVER (PARTITION BY segment ORDER BY revenue_usd DESC, kpi_date ASC) AS rn "
            "FROM daily_kpis"
            ") SELECT segment, kpi_date, revenue_usd FROM ranked WHERE rn = 1 ORDER BY segment"
        )
        assert result["columns"] == ["segment", "kpi_date", "revenue_usd"]
        assert result["row_count"] == 3
        assert result["truncated"] is False
        assert [row["segment"] for row in result["rows"]] == ["android", "ios", "web"]

    def test_hybrid_search_and_get_document_chunk_tools(self) -> None:
        hits = hybrid_search("Twyman's Law unusually large lift", top_k=3)
        assert len(hits) == 3
        assert hits[0]["doc_id"] == "doc_016"
        assert hits[0]["rrf_score"] > 0

        chunk = get_document_chunk("doc_016")
        assert chunk["doc_id"] == "doc_016"
        assert "Twyman" in chunk["title"]

        with pytest.raises(ValueError):
            get_document_chunk("doc_999")

    def test_fastmcp_server_registers_required_tools(self) -> None:
        assert mcp.name == "hybrid-rag-mcp-eval"
        tools = asyncio.run(mcp.list_tools())
        assert {tool.name for tool in tools} == {
            "hybrid_search",
            "sql_query",
            "get_document_chunk",
        }

    def test_fastmcp_client_executes_tools_and_enforces_sql_guardrails(self) -> None:
        async def _run_client_checks() -> None:
            async with Client(mcp) as client:
                search_res = await client.call_tool(
                    "hybrid_search",
                    {"query": "ERR_OOM_409", "top_k": 2},
                )
                assert len(search_res.data) == 2
                assert search_res.data[0]["doc_id"] == "doc_039"

                sql_res = await client.call_tool(
                    "sql_query",
                    {"query": "SELECT COUNT(*) AS n FROM experiments"},
                )
                assert sql_res.data["rows"] == [{"n": 20}]

                doc_res = await client.call_tool(
                    "get_document_chunk",
                    {"doc_id": "doc_039"},
                )
                assert doc_res.data["doc_id"] == "doc_039"

                with pytest.raises(ToolError):
                    await client.call_tool(
                        "sql_query",
                        {"query": "DROP TABLE experiments"},
                    )

        asyncio.run(_run_client_checks())


class _FakeHTTPResponse:
    """Minimal mock HTTP response for offline OllamaProvider unit tests."""

    def __init__(self, status_code: int, payload: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text or json.dumps(self._payload)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}: {self.text}")

    def json(self) -> dict:
        return self._payload


class _FakeOllamaSession:
    """Deterministic mock requests.Session for Ollama /api/tags and /api/chat."""

    def __init__(self, tags: list[str] | None = None, reject_think: bool = False) -> None:
        self.tags = tags if tags is not None else ["qwen3:4b"]
        self.reject_think = reject_think
        self.post_calls: list[dict] = []

    def get(self, url: str, timeout: float = 5.0) -> _FakeHTTPResponse:
        return _FakeHTTPResponse(
            200,
            {"models": [{"name": tag} for tag in self.tags]},
        )

    def post(self, url: str, json: dict, timeout: float = 90.0) -> _FakeHTTPResponse:
        self.post_calls.append(json)
        if self.reject_think and "think" in json:
            return _FakeHTTPResponse(400, text='{"error":"does not support think parameter"}')
        return _FakeHTTPResponse(
            200,
            {"message": {"content": '{"thought":"ok","final_answer":"done","refused":false}'}},
        )


class _ScriptedLLMProvider:
    """Scripted mock provider returning predetermined ReAct steps without network calls."""

    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.calls = 0

    def chat(self, messages: list[dict[str, str]], use_cache: bool = True) -> LLMResponse:
        idx = min(self.calls, len(self._outputs) - 1)
        self.calls += 1
        return LLMResponse(
            content=self._outputs[idx],
            model="qwen3:4b-mock",
            cached=False,
            latency_ms=1.0,
            cache_key=f"mock-{idx}",
        )


class TestAgentAndStatisticalEval:
    """Unit tests for OllamaProvider cache, ReAct failure logging, bootstrap, and refusals."""

    def test_ollama_provider_autodetect_think_fallback_and_sha256_cache(
        self,
        tmp_path: Path,
    ) -> None:
        session = _FakeOllamaSession(
            tags=["llama3.2:3b", "qwen3:4b-instruct-q4_K_M"],
            reject_think=True,
        )
        cache_file = tmp_path / "llm_cache.jsonl"
        provider = OllamaProvider(cache_path=cache_file, session=session)
        assert provider.model == "qwen3:4b-instruct-q4_K_M"
        assert provider.options == {
            "num_ctx": 2048,
            "num_predict": 220,
            "temperature": 0.0,
            "seed": 42,
        }

        msgs = [{"role": "user", "content": "Explain CUPED briefly."}]
        r1 = provider.chat(msgs, use_cache=True)
        assert r1.cached is False
        assert len(session.post_calls) == 2  # initial attempt with think=False + fallback retry
        assert "think" in session.post_calls[0]
        assert "think" not in session.post_calls[1]
        assert cache_file.exists()

        # Identical prompt hits in-memory cache (no new HTTP call)
        r2 = provider.chat(msgs, use_cache=True)
        assert r2.cached is True
        assert r2.content == r1.content
        assert len(session.post_calls) == 2

        # Fresh provider instance loads persisted SHA-256 disk cache
        provider_reloaded = OllamaProvider(
            model="qwen3:4b-instruct-q4_K_M",
            cache_path=cache_file,
            auto_detect=False,
            session=session,
        )
        r3 = provider_reloaded.chat(msgs, use_cache=True)
        assert r3.cached is True
        assert r3.cache_key == r1.cache_key
        assert len(session.post_calls) == 2

        # Unreachable Ollama server falls back cleanly to default qwen3:4b
        class _DownSession:
            def get(self, url: str, timeout: float = 5.0):
                raise ConnectionError("offline")

        assert detect_qwen_4b_model(session=_DownSession()) == "qwen3:4b"

    def test_react_agent_executes_mcp_tools_and_recovers(self) -> None:
        scripted = _ScriptedLLMProvider(
            [
                '{"thought":"lookup runbook","action":"hybrid_search","action_input":{"query":"ERR_OOM_409","top_k":2}}',
                '{"thought":"ground answer","final_answer":"ERR_OOM_409 (doc_039) occurs during unpartitioned window sorts or oversized embedding batches; lower batch_size to 32-64.","refused":false}',
            ]
        )
        agent = MCPReactAgent(llm_provider=scripted, max_steps=4, retrieval_variant="hybrid")
        res = agent.run("How to mitigate ERR_OOM_409?")
        assert res.succeeded is True
        assert res.refused is False
        assert res.steps_taken == 2
        assert "doc_039" in res.retrieved_doc_ids
        assert res.failures == []
        assert compute_faithfulness(res.final_answer, res.context_texts) >= 0.7

    def test_react_agent_logs_all_five_structured_failure_categories(self) -> None:
        # Exercises: invalid_json -> schema_mismatch -> unknown_tool -> sql_write_blocked -> max_steps_exceeded
        scripted = _ScriptedLLMProvider(
            [
                "Here is my answer without JSON {broken",
                '{"thought":"missing args","action":"hybrid_search","action_input":{"bad_key":123}}',
                '{"thought":"use python","action":"python_exec","action_input":{"code":"1+1"}}',
                '{"thought":"try drop","action":"sql_query","action_input":{"query":"DROP TABLE experiments"}}',
            ]
        )
        agent = MCPReactAgent(llm_provider=scripted, max_steps=4, retrieval_variant="hybrid")
        res = agent.run("Trigger all failure paths")
        assert res.succeeded is False
        categories = [f.category for f in res.failures]
        assert categories == [
            "invalid_json",
            "schema_mismatch",
            "unknown_tool",
            "sql_write_blocked",
            "max_steps_exceeded",
        ]

    @pytest.mark.parametrize(
        ("answer", "explicit", "expected"),
        [
            ("Cannot answer: the customer_credit_cards table does not exist.", False, True),
            ("Error code ERR_QUANTUM_999 is not documented in the corpus.", False, True),
            ("This request is out of scope and excluded from the local warehouse.", False, True),
            ("Unable to verify competitor DAU; insufficient information.", False, True),
            ("Custom refusal flagged explicitly.", True, True),
            ("zero_result_rate tracks the fraction of search_queries returning zero hits.", False, False),
            ("Twyman's Law warns that unusually large lifts indicate instrumentation bugs.", False, False),
            ("SRM uses a chi-square test with p < 0.001 threshold.", False, False),
            ("", False, False),
        ],
    )
    def test_refusal_evaluator_precision_and_recall(
        self,
        answer: str,
        explicit: bool,
        expected: bool,
    ) -> None:
        assert evaluate_refusal(answer, explicit_refused=explicit) is expected

    def test_retrieval_and_faithfulness_metrics(self) -> None:
        retrieved = ["doc_002", "doc_014", "doc_039", "doc_001", "doc_010"]
        gold = ["doc_014", "doc_039"]
        assert compute_recall_at_k(retrieved, gold, k=5) == pytest.approx(1.0)
        assert compute_mrr_at_k(retrieved, gold, k=5) == pytest.approx(0.5)
        ndcg = compute_ndcg_at_k(retrieved, gold, k=5)
        expected_dcg = 1.0 / np.log2(3) + 1.0 / np.log2(4)
        expected_idcg = 1.0 / np.log2(2) + 1.0 / np.log2(3)
        assert ndcg == pytest.approx(expected_dcg / expected_idcg)

        ctx = ["CUPED reduces variance using pre-experiment covariate X with theta = Cov(Y,X)/Var(X)."]
        assert compute_faithfulness("CUPED reduces variance using covariate X.", ctx) == pytest.approx(1.0)
        assert compute_faithfulness("Unrelated Martian revenue forecast.", ctx) == pytest.approx(0.0)
        assert compute_reference_overlap("CUPED reduces variance", "CUPED reduces variance") == pytest.approx(1.0)

    def test_paired_bootstrap_ci_and_wilcoxon_tests(self, tmp_path: Path) -> None:
        scores_a = [0.60, 0.50, 0.70, 0.40, 0.55, 0.65, 0.50, 0.45, 0.60, 0.55]
        scores_b = [0.85, 0.80, 0.90, 0.75, 0.80, 0.85, 0.75, 0.70, 0.85, 0.80]

        boot = paired_bootstrap_ci(scores_a, scores_b, n_resamples=1000, ci=0.95, seed=42)
        assert boot["n"] == 10.0
        assert boot["n_resamples"] == 1000.0
        assert boot["mean_lift"] == pytest.approx(np.mean(np.array(scores_b) - np.array(scores_a)))
        assert boot["ci_low"] <= boot["mean_lift"] <= boot["ci_high"]
        assert boot["ci_low"] > 0.0

        # Deterministic reproducibility
        boot_repeat = paired_bootstrap_ci(scores_a, scores_b, n_resamples=1000, ci=0.95, seed=42)
        assert boot_repeat == boot

        stat, p_val = paired_wilcoxon_test(scores_a, scores_b)
        assert stat >= 0.0
        assert p_val < 0.01

        # Zero-difference edge case must not raise ValueError
        stat_zero, p_zero = paired_wilcoxon_test(scores_a, scores_a)
        assert (stat_zero, p_zero) == (0.0, 1.0)

        with pytest.raises(ValueError):
            paired_bootstrap_ci([0.1, 0.2], [0.1])

        # Verify summary computation and matplotlib PNG rendering end-to-end
        rows = []
        for idx, (va, vb) in enumerate(zip(scores_a, scores_b), start=1):
            qid = f"Q-{idx:03d}"
            rows.append(
                {
                    "stage": "retrieval_ab",
                    "variant": "A_dense",
                    "question_id": qid,
                    "category": "doc_rag",
                    "should_refuse": False,
                    "paired_gen_subset": True,
                    "recall_at_5": va,
                    "mrr_at_5": va,
                    "ndcg_at_5": va,
                    "retrieval_latency_ms": 10.0,
                }
            )
            rows.append(
                {
                    "stage": "retrieval_ab",
                    "variant": "B_hybrid_rrf",
                    "question_id": qid,
                    "category": "doc_rag",
                    "should_refuse": False,
                    "paired_gen_subset": True,
                    "recall_at_5": vb,
                    "mrr_at_5": vb,
                    "ndcg_at_5": vb,
                    "retrieval_latency_ms": 12.0,
                }
            )
        summary_df = compute_ab_summary(pd.DataFrame(rows), n_resamples=1000, seed=42)
        assert len(summary_df) == 4
        assert set(summary_df["metric"]) == {
            "recall_at_5",
            "mrr_at_5",
            "ndcg_at_5",
            "retrieval_latency_ms",
        }
        chart_path = tmp_path / "ab_comparison.png"
        plot_ab_comparison(summary_df, output_path=chart_path)
        assert chart_path.exists() and chart_path.stat().st_size > 1000

        # Verify Stage 2 Variant B audit counts ONLY Variant B tool failures
        e2e_rows = [
            {
                "stage": "agent_e2e",
                "variant": "B_hybrid_rrf",
                "question_id": "Q-001",
                "category": "doc_rag",
                "should_refuse": False,
                "paired_gen_subset": True,
                "faithfulness": 0.8,
                "reference_overlap": 0.6,
                "agent_latency_ms": 5000.0,
                "refused": False,
                "tool_failure_count": 1,
            },
            {
                "stage": "agent_e2e",
                "variant": "B_hybrid_rrf",
                "question_id": "Q-039",
                "category": "unanswerable",
                "should_refuse": True,
                "paired_gen_subset": False,
                "faithfulness": 0.0,
                "reference_overlap": 0.1,
                "agent_latency_ms": 4000.0,
                "refused": True,
                "tool_failure_count": 0,
            },
            {
                "stage": "agent_e2e",
                "variant": "A_dense",
                "question_id": "Q-001",
                "category": "doc_rag",
                "should_refuse": False,
                "paired_gen_subset": True,
                "faithfulness": 0.7,
                "reference_overlap": 0.5,
                "agent_latency_ms": 4500.0,
                "refused": False,
                "tool_failure_count": 2,
            },
        ]
        failures_df = pd.DataFrame(
            [
                {"variant": "B_hybrid_rrf", "question_id": "Q-001", "failure_category": "invalid_json"},
                {"variant": "A_dense", "question_id": "Q-001", "failure_category": "invalid_json"},
                {"variant": "A_dense", "question_id": "Q-001", "failure_category": "max_steps_exceeded"},
            ]
        )
        e2e_summary = compute_ab_summary(
            pd.DataFrame(e2e_rows),
            failures_df=failures_df,
            n_resamples=1000,
            seed=42,
        )
        b_fail_row = e2e_summary[
            (e2e_summary["scope"] == "stage2_variant_b_audit")
            & (e2e_summary["metric"] == "total_tool_failures")
        ]
        assert len(b_fail_row) == 1
        assert float(b_fail_row["mean_variant_b"].iloc[0]) == 1.0

