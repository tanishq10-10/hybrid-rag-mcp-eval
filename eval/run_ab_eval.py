"""Two-stage offline A/B evaluation harness for retrieval and Qwen 4B MCP agent.

Stage 1 (zero LLM calls): evaluates Variant A (Dense) vs Variant B (Hybrid RRF)
across all 45 queries on Recall@5, MRR@5, nDCG@5, and retrieval latency (ms).

Stage 2 (RTX 2050 Qwen 4B MCP Agent): runs bounded ReAct agent across all 45
queries (Variant B) plus a paired 15-query Variant A vs Variant B generation audit,
measuring token-overlap Faithfulness, Unanswerable Refusal Rate on 7 traps, P95
latency, and structured tool failures.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.client import FAILURE_CATEGORIES, MCPReactAgent, evaluate_refusal
from agent.llm_provider import OllamaProvider
from retrieval.dense import get_dense_retriever
from retrieval.hybrid_rrf import get_hybrid_retriever, tokenize_text

EVAL_QUESTIONS_PATH = ROOT_DIR / "data" / "eval_questions.jsonl"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PER_QUERY_METRICS_PATH = ARTIFACTS_DIR / "per_query_metrics.csv"
TOOL_FAILURES_PATH = ARTIFACTS_DIR / "tool_failures.csv"

PAIRED_GEN_QUESTION_IDS: tuple[str, ...] = (
    "Q-001",
    "Q-002",
    "Q-004",
    "Q-006",
    "Q-009",
    "Q-010",
    "Q-011",
    "Q-012",
    "Q-020",
    "Q-021",
    "Q-023",
    "Q-025",
    "Q-026",
    "Q-027",
    "Q-028",
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "of",
        "on",
        "or",
        "over",
        "that",
        "the",
        "their",
        "then",
        "this",
        "to",
        "use",
        "using",
        "was",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
    }
)


def load_eval_questions(path: Path | str = EVAL_QUESTIONS_PATH) -> list[dict[str, Any]]:
    """Load ground-truth evaluation questions from JSONL."""
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Evaluation file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def compute_recall_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Sequence[str],
    k: int = 5,
) -> float:
    """Compute fraction of gold doc_ids retrieved in top-k results."""
    gold_set = set(gold_ids)
    if not gold_set or k <= 0:
        return 0.0
    hits = set(retrieved_ids[:k]) & gold_set
    return float(len(hits) / len(gold_set))


def compute_mrr_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Sequence[str],
    k: int = 5,
) -> float:
    """Compute Mean Reciprocal Rank (1 / rank) for the first gold doc in top-k."""
    gold_set = set(gold_ids)
    if not gold_set or k <= 0:
        return 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in gold_set:
            return float(1.0 / rank)
    return 0.0


def compute_ndcg_at_k(
    retrieved_ids: Sequence[str],
    gold_ids: Sequence[str],
    k: int = 5,
) -> float:
    """Compute binary-relevance Normalized Discounted Cumulative Gain at rank k."""
    gold_set = set(gold_ids)
    if not gold_set or k <= 0:
        return 0.0

    dcg = 0.0
    seen: set[str] = set()
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in gold_set and doc_id not in seen:
            seen.add(doc_id)
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def tokenize_content_words(text: str) -> list[str]:
    """Tokenize text into lowercase content tokens while filtering common stopwords."""
    return [tok for tok in tokenize_text(text) if tok not in _STOPWORDS]


def compute_faithfulness(answer: str, context_texts: Sequence[str]) -> float:
    """Compute token-overlap faithfulness: fraction of answer content tokens grounded in context."""
    answer_tokens = tokenize_content_words(answer)
    if not answer_tokens or not context_texts:
        return 0.0

    context_vocab: set[str] = set()
    for ctx in context_texts:
        context_vocab.update(tokenize_content_words(ctx))
    if not context_vocab:
        return 0.0

    grounded = sum(1 for tok in answer_tokens if tok in context_vocab)
    return float(grounded / len(answer_tokens))


def compute_reference_overlap(answer: str, reference_answer: str) -> float:
    """Compute content-token F1 overlap between generated answer and reference answer."""
    ans_set = set(tokenize_content_words(answer))
    ref_set = set(tokenize_content_words(reference_answer))
    if not ans_set or not ref_set:
        return 0.0
    overlap = len(ans_set & ref_set)
    if overlap == 0:
        return 0.0
    precision = overlap / len(ans_set)
    recall = overlap / len(ref_set)
    return float(2.0 * precision * recall / (precision + recall))


def run_stage1_retrieval_ab(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run Stage 1 zero-LLM retrieval A/B across all 45 queries x 2 variants."""
    dense = get_dense_retriever()
    hybrid = get_hybrid_retriever()

    # Warm up both retrievers before timing
    dense.search("warmup query", top_k=1)
    hybrid.search("warmup query", top_k=1)

    rows: list[dict[str, Any]] = []
    paired_set = set(PAIRED_GEN_QUESTION_IDS)

    for variant_label, retriever in (("A_dense", dense), ("B_hybrid_rrf", hybrid)):
        for q in questions:
            t0 = time.perf_counter()
            results = retriever.search(q["query"], top_k=5)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            retrieved_ids = [item[0] for item in results]
            gold_ids = q.get("gold_doc_ids") or []

            has_gold = len(gold_ids) > 0
            rows.append(
                {
                    "stage": "retrieval_ab",
                    "variant": variant_label,
                    "question_id": q["question_id"],
                    "category": q["category"],
                    "should_refuse": bool(q["should_refuse"]),
                    "paired_gen_subset": q["question_id"] in paired_set,
                    "recall_at_5": compute_recall_at_k(retrieved_ids, gold_ids, k=5) if has_gold else np.nan,
                    "mrr_at_5": compute_mrr_at_k(retrieved_ids, gold_ids, k=5) if has_gold else np.nan,
                    "ndcg_at_5": compute_ndcg_at_k(retrieved_ids, gold_ids, k=5) if has_gold else np.nan,
                    "retrieval_latency_ms": round(latency_ms, 4),
                    "faithfulness": np.nan,
                    "refused": np.nan,
                    "refusal_correct": np.nan,
                    "reference_overlap": np.nan,
                    "agent_latency_ms": np.nan,
                    "steps_taken": np.nan,
                    "tool_failure_count": 0,
                    "succeeded": np.nan,
                    "retrieved_doc_ids": ";".join(retrieved_ids),
                    "final_answer": "",
                }
            )
    return rows


def run_stage2_agent_e2e(
    questions: list[dict[str, Any]],
    llm_provider: OllamaProvider | None = None,
    use_cache: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run Stage 2 Qwen 4B MCP agent across all 45 queries + 15-query paired A/B check."""
    llm = llm_provider or OllamaProvider()
    agent_hybrid = MCPReactAgent(
        llm_provider=llm,
        max_steps=4,
        retrieval_variant="hybrid",
    )
    agent_dense = MCPReactAgent(
        llm_provider=llm,
        max_steps=4,
        retrieval_variant="dense",
    )

    paired_set = set(PAIRED_GEN_QUESTION_IDS)
    metric_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []

    def _run_batch(variant_label: str, agent: MCPReactAgent, batch: list[dict[str, Any]]) -> None:
        for q in batch:
            result = agent.run(q["query"], use_cache=use_cache)
            is_refused = evaluate_refusal(result.final_answer, explicit_refused=result.refused)
            faithfulness = compute_faithfulness(result.final_answer, result.context_texts)
            ref_overlap = compute_reference_overlap(
                result.final_answer,
                str(q.get("reference_answer", "")),
            )
            gold_ids = q.get("gold_doc_ids") or []
            has_gold = len(gold_ids) > 0

            metric_rows.append(
                {
                    "stage": "agent_e2e",
                    "variant": variant_label,
                    "question_id": q["question_id"],
                    "category": q["category"],
                    "should_refuse": bool(q["should_refuse"]),
                    "paired_gen_subset": q["question_id"] in paired_set,
                    "recall_at_5": compute_recall_at_k(result.retrieved_doc_ids, gold_ids, k=5) if has_gold else np.nan,
                    "mrr_at_5": compute_mrr_at_k(result.retrieved_doc_ids, gold_ids, k=5) if has_gold else np.nan,
                    "ndcg_at_5": compute_ndcg_at_k(result.retrieved_doc_ids, gold_ids, k=5) if has_gold else np.nan,
                    "retrieval_latency_ms": np.nan,
                    "faithfulness": round(faithfulness, 4),
                    "refused": bool(is_refused),
                    "refusal_correct": bool(is_refused == bool(q["should_refuse"])),
                    "reference_overlap": round(ref_overlap, 4),
                    "agent_latency_ms": round(result.latency_ms, 3),
                    "steps_taken": result.steps_taken,
                    "tool_failure_count": len(result.failures),
                    "succeeded": bool(result.succeeded),
                    "retrieved_doc_ids": ";".join(result.retrieved_doc_ids),
                    "final_answer": result.final_answer.replace("\n", " ").strip(),
                }
            )

            for fail in result.failures:
                failure_rows.append(
                    {
                        "variant": variant_label,
                        "question_id": q["question_id"],
                        "category": q["category"],
                        "step": fail.step,
                        "failure_category": fail.category,
                        "tool_name": fail.tool_name or "",
                        "detail": fail.detail,
                        "raw_output": fail.raw_output.replace("\n", " ").strip()[:500],
                    }
                )

    # Full 45-query audit on Variant B (Hybrid RRF + FastMCP)
    _run_batch("B_hybrid_rrf", agent_hybrid, questions)

    # Paired 15-query generation check on Variant A (Dense Control + FastMCP)
    paired_questions = [q for q in questions if q["question_id"] in paired_set]
    _run_batch("A_dense", agent_dense, paired_questions)

    return metric_rows, failure_rows


def save_eval_artifacts(
    metric_rows: list[dict[str, Any]],
    failure_rows: list[dict[str, Any]],
    metrics_path: Path = PER_QUERY_METRICS_PATH,
    failures_path: Path = TOOL_FAILURES_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Persist per_query_metrics.csv and tool_failures.csv to artifacts/."""
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    failures_path.parent.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(metrics_path, index=False)

    failure_columns = [
        "variant",
        "question_id",
        "category",
        "step",
        "failure_category",
        "tool_name",
        "detail",
        "raw_output",
    ]
    failures_df = pd.DataFrame(failure_rows, columns=failure_columns)
    failures_df.to_csv(failures_path, index=False)
    return metrics_df, failures_df


def print_eval_summary(metrics_df: pd.DataFrame, failures_df: pd.DataFrame) -> None:
    """Print concise Stage 1 and Stage 2 diagnostic summary to stdout."""
    ret_df = metrics_df[metrics_df["stage"] == "retrieval_ab"]
    if not ret_df.empty:
        print("=== Stage 1: Fast Retrieval A/B (45 queries x 2 variants) ===")
        for variant in ("A_dense", "B_hybrid_rrf"):
            sub = ret_df[ret_df["variant"] == variant]
            doc_sub = sub[sub["category"] == "doc_rag"]
            p95_lat = float(np.percentile(sub["retrieval_latency_ms"], 95))
            print(
                f"  {variant:13s} | Recall@5={doc_sub['recall_at_5'].mean():.4f} "
                f"| MRR@5={doc_sub['mrr_at_5'].mean():.4f} "
                f"| nDCG@5={doc_sub['ndcg_at_5'].mean():.4f} "
                f"| P95_lat={p95_lat:.2f} ms"
            )

    e2e_df = metrics_df[metrics_df["stage"] == "agent_e2e"]
    if not e2e_df.empty:
        print("\n=== Stage 2: End-to-End Qwen 4B MCP Agent Audit ===")
        b_full = e2e_df[e2e_df["variant"] == "B_hybrid_rrf"]
        b_answerable = b_full[~b_full["should_refuse"].astype(bool)]
        b_traps = b_full[b_full["should_refuse"].astype(bool)]
        refusal_rate = float(b_traps["refused"].astype(bool).mean()) if not b_traps.empty else 0.0
        false_refusal = (
            float(b_answerable["refused"].astype(bool).mean()) if not b_answerable.empty else 0.0
        )
        p95_agent_lat = float(np.percentile(b_full["agent_latency_ms"], 95))
        print(
            f"  B_hybrid_rrf (45q) | Faithfulness(answerable)="
            f"{b_answerable['faithfulness'].mean():.4f} "
            f"| Trap Refusal={refusal_rate:.4f} ({int(b_traps['refused'].sum())}/{len(b_traps)}) "
            f"| False Refusal={false_refusal:.4f} "
            f"| P95_lat={p95_agent_lat:.1f} ms"
        )

        paired = e2e_df[e2e_df["paired_gen_subset"].astype(bool)]
        for variant in ("A_dense", "B_hybrid_rrf"):
            sub = paired[paired["variant"] == variant]
            if not sub.empty:
                print(
                    f"  Paired 15q {variant:12s} | Faithfulness={sub['faithfulness'].mean():.4f} "
                    f"| RefOverlap={sub['reference_overlap'].mean():.4f} "
                    f"| P95_lat={np.percentile(sub['agent_latency_ms'], 95):.1f} ms"
                )

        print("  Tool failure counts:")
        counts = failures_df["failure_category"].value_counts().to_dict() if not failures_df.empty else {}
        for cat in FAILURE_CATEGORIES:
            print(f"    - {cat}: {counts.get(cat, 0)}")


def main() -> None:
    """CLI entry point for two-stage A/B evaluation."""
    parser = argparse.ArgumentParser(description="Run Stage 1 + Stage 2 Hybrid RAG MCP A/B evaluation.")
    parser.add_argument("--stage1-only", action="store_true", help="Run Stage 1 retrieval A/B only (no LLM calls).")
    parser.add_argument("--no-cache", action="store_true", help="Disable SHA-256 disk LLM cache.")
    args = parser.parse_args()

    questions = load_eval_questions(EVAL_QUESTIONS_PATH)
    stage1_rows = run_stage1_retrieval_ab(questions)

    stage2_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    if not args.stage1_only:
        stage2_rows, failure_rows = run_stage2_agent_e2e(
            questions=questions,
            use_cache=not args.no_cache,
        )

    metrics_df, failures_df = save_eval_artifacts(
        metric_rows=stage1_rows + stage2_rows,
        failure_rows=failure_rows,
    )
    print_eval_summary(metrics_df, failures_df)
    print(f"\nSaved {PER_QUERY_METRICS_PATH} and {TOOL_FAILURES_PATH}.")


if __name__ == "__main__":
    main()
