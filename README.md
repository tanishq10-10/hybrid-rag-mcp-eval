# hybrid-rag-mcp-eval

A 100% offline **Hybrid RAG + Read-Only SQLite FastMCP Analytics Agent** and paired A/B evaluation framework, tuned to run locally on a 4 GB NVIDIA RTX 2050 with `qwen3:4b` via Ollama and `all-MiniLM-L6-v2` embeddings.

---

## Architecture Overview

```text
  [Deterministic Ingestion: ingestion/build_index.py]
     ├── data/corpus_docs.jsonl       (60 technical, A/B, ML, SQL, and error-runbook docs)
     ├── data/structured_metrics.db   (SQLite: experiments, model_runs, daily_kpis)
     ├── data/eval_questions.jsonl    (45 queries: 30 doc_rag, 8 sql_metric, 7 unanswerable)
     ├── artifacts/bm25_index.pkl     (BM25Okapi lexical index preserving error codes)
     └── artifacts/faiss.index        (L2-normalized 384-d all-MiniLM-L6-v2 IndexFlatIP)
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
  Variant A (Control)     Variant B (Treatment)
  retrieval/dense.py      retrieval/hybrid_rrf.py
  FAISS cosine search     BM25 + FAISS via RRF (k=60)
        │                       │
        └───────────┬───────────┘
                    ▼
  [Offline FastMCP Server: mcp_server/server.py]
     ├── hybrid_search(query, top_k=5)
     ├── sql_query(query)          <-- 3-layer read-only guard:
     │                                 1. validate_readonly_sql()
     │                                 2. SQLite ?mode=ro URI
     │                                 3. sqlite3.Connection.set_authorizer()
     └── get_document_chunk(doc_id)
                    │
                    ▼
  [Bounded ReAct Agent: agent/client.py + agent/llm_provider.py]
     ├── OllamaProvider (qwen3:4b, num_ctx=2048, num_predict=220, seed=42, think=false, format="json")
     ├── SHA-256 disk response cache (artifacts/llm_cache.jsonl)
     └── max_steps=4 ReAct loop logging 5 failure categories -> artifacts/tool_failures.csv
                    │
                    ▼
  [Two-Stage Statistical Evaluation: eval/run_ab_eval.py + eval/stats_test.py]
     ├── Stage 1: Fast Retrieval A/B (45 queries x 2 variants, zero LLM calls)
     ├── Stage 2: End-to-End qwen3:4b Audit (45q Variant B + 15q paired Variant A vs B)
     └── 1,000-resample paired bootstrap CI + two-sided Wilcoxon signed-rank test
```

### Key Components
- **`ingestion/build_index.py`**: Deterministically constructs the 60-doc corpus (SQL window functions, SRM, CUPED, OEC, Twyman's Law, PR-AUC, Asymmetric Focal Loss, `ERR_OOM_409`, `HTTP_429_QUOTA`), the 3-table SQLite analytics warehouse (`experiments` = 20 rows, `model_runs` = 24 rows, `daily_kpis` = 180 rows across `web`/`ios`/`android`), the 45-question evaluation benchmark, and both retrieval indices.
- **`retrieval/dense.py`** & **`retrieval/hybrid_rrf.py`**: Variant A (dense `IndexFlatIP` cosine similarity) vs Variant B (BM25 + FAISS combined with `1 / (60 + rank_dense) + 1 / (60 + rank_bm25)`).
- **`mcp_server/server.py`**: FastMCP server enforcing strict read-only SQL execution—blocking `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `PRAGMA`, `ATTACH`, `DETACH`, `VACUUM`, `CREATE`, `REPLACE`, `LOAD_EXTENSION`, comment-obfuscated mutations, and multi-statement `;` payloads.
- **`agent/llm_provider.py`** & **`agent/client.py`**: Local `OllamaProvider` with loopback proxy bypass (`trust_env = False`), JSON-constrained generation (`format="json"`), automatic HTTP 500 `token repeat limit reached` recovery (`temperature=0.2, repeat_penalty=1.15`), and SHA-256 caching paired with a `max_steps=4` ReAct loop over `fastmcp.Client`.

---

## Verified Evaluation Results

### Stage 1: Fast Retrieval A/B (45 Queries × 2 Variants, Zero LLM Calls)

Metrics computed over the 30 `doc_rag` queries with gold `doc_ids` (`n=30`), plus retrieval latency across all 45 queries (`n=45`), evaluated via 1,000-resample paired bootstrap and two-sided Wilcoxon signed-rank tests (`eval/stats_test.py`):

| Metric | Scope | Variant A (`A_dense`) | Variant B (`B_hybrid_rrf`) | Mean Lift (`B - A`) | 95% Bootstrap CI | Wilcoxon `p`-value |
|---|---|---:|---:|---:|---:|---:|
| `Recall@5` | `doc_rag` (`n=30`) | `1.0000` | `1.0000` | `0.0000` | `[0.0000, 0.0000]` | `1.0000` |
| `MRR@5` | `doc_rag` (`n=30`) | `1.0000` | `1.0000` | `0.0000` | `[0.0000, 0.0000]` | `1.0000` |
| `nDCG@5` | `doc_rag` (`n=30`) | `1.0000` | `0.9950` | `-0.0050` | `[-0.0150, 0.0000]` | `0.3173` |
| `Retrieval Latency (ms)` | All (`n=45`) | `8.05` (P95: `10.70`) | `8.51` (P95: `10.27`) | `+0.46 ms` | `[-0.14, +0.98] ms` | `0.0138` |

> **Note on the 60-Doc Ceiling Effect:** Both retrievers hit `Recall@5 = 1.0000` and `MRR@5 = 1.0000` because a clean, non-redundant 60-document corpus with descriptive queries already allows `all-MiniLM-L6-v2` to place at least one gold document at rank 1. The single `nDCG@5` difference (`1.0000` vs `0.9950`, `p=0.3173`) comes from `Q-029` (2 gold docs), where Variant B scored `0.8503` vs `1.0000`. However, when querying by bare error codes without surrounding context (e.g., `"ERR_OOM_409"` alone), Variant A ranks the general taxonomy doc `doc_059` first and the target runbook `doc_039` second (`['doc_059', 'doc_039', 'doc_042']`), whereas Variant B promotes `doc_039` to rank 1 (`['doc_039', 'doc_059', 'doc_042']`) via BM25 exact-token matching. Larger, noisier multi-thousand-chunk corpora exhibit wider Hybrid RRF gains once dense embeddings saturate.

---

### Stage 2: End-to-End `qwen3:4b` MCP Agent Audit (RTX 2050 4 GB VRAM)

#### Full 45-Query Variant B (`B_hybrid_rrf`) Audit by Category

| Category | Queries (`n`) | Completed (`<=4` steps) | Refused | Correct Refusal Match | Mean Faithfulness | Mean Ref. Overlap | Mean Latency (ms) | Tool Failures |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `doc_rag` | `30` | `17` | `4` (false refusals) | `26/30` | `0.3793` | `0.1978` | `7,188.6` | `15` |
| `sql_metric` | `8` | `8` | `0` | `8/8` | `0.7033` | `0.5216` | `14,311.6` | `2` |
| `unanswerable` | `7` | `4` | `4` (`57.14%`) | `4/7` | `0.0758` | `0.0343` | `15,583.6` | `5` |
| **All Variant B** | **`45`** | **`29`** | **`8`** | **`38/45`** | `0.4475` (answerable, `n=38`) | — | P95: **`25,644.6`** | **`22`** |

- **Unanswerable Trap Refusal Rate (`n=7`)**: `0.5714` (`4/7`)
- **Answerable Faithfulness (`n=38`)**: `0.4475`
- **False Refusal Rate (`n=38`)**: `0.1053` (`4/38`, all in `doc_rag`; `0/8` in `sql_metric`)

#### Paired 15-Query Generation A/B (`A_dense` vs `B_hybrid_rrf`, `n=15`)

| Metric | Variant A (`A_dense`) | Variant B (`B_hybrid_rrf`) | Mean Lift (`B - A`) | 95% Bootstrap CI | Wilcoxon `p`-value |
|---|---:|---:|---:|---:|---:|
| `Faithfulness` | `0.4745` | `0.4545` | `-0.0200` | `[-0.1865, +0.1550]` | `0.8658` |
| `Reference Overlap` | `0.2970` | `0.2801` | `-0.0169` | `[-0.1009, +0.0852]` | `0.3105` |
| `Agent Latency (ms)` | `7,297.3` (P95: `20,051.0`) | `8,914.8` (P95: `24,253.8`) | `+1,617.4 ms` | `[-4,127.8, +7,244.8] ms` | `0.9780` |

![Variant A vs Variant B Comparison](artifacts/ab_comparison.png)

---

### Structured Tool-Failure Breakdown (`artifacts/tool_failures.csv`)

| Failure Category | Variant B (`45` runs) | Variant A (`15` paired runs) | Total Logged (`60` Stage 2 runs) |
|---|---:|---:|---:|
| `max_steps_exceeded` | `16` | `4` | `20` |
| `invalid_json` | `5` | `2` | `7` |
| `schema_mismatch` | `1` | `0` | `1` |
| `unknown_tool` | `0` | `0` | `0` |
| `sql_write_blocked` | `0` | `0` | `0` |
| **Total** | **`22`** | **`6`** | **`28`** |

`sql_write_blocked = 0` across all 60 live `qwen3:4b` runs (while `tests/test_pipeline.py` verifies blocking across DDL, DML, `PRAGMA`, `ATTACH`, `VACUUM`, `load_extension`, and multi-statement `;` injections). Most `max_steps_exceeded` failures occurred when the 4B model initially routed SQL-keyword `doc_rag` questions (e.g., window-function docs) to `sql_query` or retried multiple lookups before reaching `max_steps=4`.

---

## Reproducing Locally

```powershell
# 1. Install dependencies (in your project .venv or Python environment)
python -m pip install -r requirements.txt

# 2. Build corpus, SQLite DB, eval questions, BM25, and FAISS indices
python ingestion/build_index.py

# 3. Run unit & integration test suite (54 tests)
python -m pytest -v

# 4. Run Stage 1 + Stage 2 A/B evaluation (requires local Ollama with qwen3:4b)
python eval/run_ab_eval.py

# 5. Run paired bootstrap & Wilcoxon tests and regenerate chart
python eval/stats_test.py
```
