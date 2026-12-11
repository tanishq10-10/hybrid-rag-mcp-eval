"""Deterministic offline ingestion pipeline for corpus docs, SQLite metrics DB,
evaluation questions, BM25 lexical index, and normalized FAISS dense index.
"""

from __future__ import annotations

import json
import pickle
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from scipy.stats import chisquare
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from retrieval.hybrid_rrf import tokenize_text

DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"

CORPUS_PATH = DATA_DIR / "corpus_docs.jsonl"
DB_PATH = DATA_DIR / "structured_metrics.db"
EVAL_PATH = DATA_DIR / "eval_questions.jsonl"
BM25_INDEX_PATH = ARTIFACTS_DIR / "bm25_index.pkl"
FAISS_INDEX_PATH = ARTIFACTS_DIR / "faiss.index"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def build_corpus_documents() -> list[dict[str, Any]]:
    """Build 60 deterministic technical, product, DS, and runbook documents."""
    raw_docs: list[tuple[str, str, str, list[str], str]] = [
        # --- SQL Analytics (12 docs: doc_001 .. doc_012) ---
        (
            "doc_001",
            "SQL Window Functions Architecture: OVER, PARTITION BY, and ORDER BY",
            "sql_analytics",
            ["sql", "window_functions", "over", "partition_by", "analytics"],
            (
                "SQL window functions compute aggregates, rankings, or row offsets across a "
                "set of rows related to the current row without collapsing rows like GROUP BY. "
                "The syntax `func() OVER (PARTITION BY group_col ORDER BY sort_col)` defines "
                "independent partitions; omitting PARTITION BY treats the entire query result "
                "as one global window, which can force single-node sorts and cause ERR_OOM_409 "
                "on large event tables. Window functions execute logically after FROM, WHERE, "
                "GROUP BY, and HAVING, but before final ORDER BY and LIMIT."
            ),
        ),
        (
            "doc_002",
            "Ranking Functions Compared: ROW_NUMBER, RANK, and DENSE_RANK",
            "sql_analytics",
            ["sql", "row_number", "rank", "dense_rank", "cte"],
            (
                "When assigning ranks inside a partition via `ORDER BY metric DESC`, "
                "`ROW_NUMBER()` assigns strictly unique sequential integers (1, 2, 3, 4) by "
                "breaking ties arbitrarily unless secondary tie-breaker columns are given. "
                "`RANK()` assigns identical ranks to ties and leaves gaps (1, 2, 2, 4), "
                "whereas `DENSE_RANK()` assigns identical ranks without gaps (1, 2, 2, 3). "
                "In SQLite and standard ANSI SQL without `QUALIFY`, wrap `ROW_NUMBER()` inside "
                "a Common Table Expression (`WITH ranked AS (...)`) and filter `WHERE rn = 1` "
                "for deterministic top-N-per-group selection."
            ),
        ),
        (
            "doc_003",
            "Row Offset Analytics with LAG and LEAD",
            "sql_analytics",
            ["sql", "lag", "lead", "retention", "time_series"],
            (
                "`LAG(col, offset, default)` retrieves a value from a preceding row within "
                "the same partition, while `LEAD(col, offset, default)` peeks forward at a "
                "subsequent row. Typical data science patterns include computing day-over-day "
                "KPI deltas (`revenue_usd - LAG(revenue_usd, 1) OVER (PARTITION BY segment "
                "ORDER BY kpi_date)`), inter-visit gaps (`julianday(ts) - julianday(LAG(ts))`), "
                "and funnel transition times. Always supply an explicit default (such as NULL "
                "or 0) and ensure `ORDER BY` is deterministic so offset calculations remain reproducible."
            ),
        ),
        (
            "doc_004",
            "Rolling Metrics with ROWS BETWEEN vs RANGE BETWEEN Window Frames",
            "sql_analytics",
            ["sql", "rows_between", "range_between", "moving_average", "rolling"],
            (
                "Rolling 7-day averages and cumulative totals rely on window frame clauses. "
                "`ROWS BETWEEN 6 PRECEDING AND CURRENT ROW` counts physical rows regardless of "
                "duplicate or missing dates, requiring a dense calendar spine first. By contrast, "
                "`RANGE BETWEEN` defines logical value intervals (for example, numeric or date "
                "offsets) and includes all peer rows sharing the same `ORDER BY` value. Note "
                "that `SUM(x) OVER (ORDER BY dt)` defaults to `RANGE BETWEEN UNBOUNDED PRECEDING "
                "AND CURRENT ROW`, which aggregates tied `dt` rows together unless `ROWS` is specified."
            ),
        ),
        (
            "doc_005",
            "Clickstream Sessionization Using LAG and Cumulative Sum",
            "sql_analytics",
            ["sql", "sessionization", "lag", "window_functions", "clickstream"],
            (
                "To group raw clickstream events into sessions using a 30-minute inactivity "
                "threshold, first flag session starts with `CASE WHEN prev_ts IS NULL OR "
                "(julianday(event_ts) - julianday(prev_ts)) * 1440 > 30 THEN 1 ELSE 0 END` "
                "where `prev_ts = LAG(event_ts) OVER (PARTITION BY user_id ORDER BY event_ts)`. "
                "Next, compute a monotonically increasing `session_seq = SUM(is_new_session) "
                "OVER (PARTITION BY user_id ORDER BY event_ts ROWS BETWEEN UNBOUNDED PRECEDING "
                "AND CURRENT ROW)` to assign a unique session identifier per user."
            ),
        ),
        (
            "doc_006",
            "FIRST_VALUE and LAST_VALUE Frame Pitfall in Attribution Queries",
            "sql_analytics",
            ["sql", "first_value", "last_value", "attribution", "window_frame"],
            (
                "`FIRST_VALUE(channel)` returns the first touchpoint in a partition cleanly "
                "under default framing, making first-touch attribution straightforward. However, "
                "`LAST_VALUE(channel)` frequently surprises analysts because the default frame "
                "ends at `CURRENT ROW`, causing `LAST_VALUE` to return the current row itself "
                "rather than the partition's final event. Always specify `ROWS BETWEEN UNBOUNDED "
                "PRECEDING AND UNBOUNDED FOLLOWING` when querying `LAST_VALUE()` for last-touch "
                "marketing attribution or final checkout status."
            ),
        ),
        (
            "doc_007",
            "Deduplicating Streaming Event Tables with QUALIFY and CTE Patterns",
            "sql_analytics",
            ["sql", "deduplication", "qualify", "row_number", "etl"],
            (
                "At-least-once event ingestion pipelines often emit duplicate event IDs. "
                "Warehouses like Snowflake and BigQuery support `QUALIFY ROW_NUMBER() OVER "
                "(PARTITION BY event_id ORDER BY ingested_at DESC) = 1` to filter window "
                "outputs directly without nesting. In SQLite and PostgreSQL, express the "
                "identical deduplication logic using a CTE: `WITH deduped AS (SELECT *, "
                "ROW_NUMBER() OVER (PARTITION BY event_id ORDER BY ingested_at DESC) AS rn "
                "FROM raw_events) SELECT * FROM deduped WHERE rn = 1`."
            ),
        ),
        (
            "doc_008",
            "Cohort Retention Curves via MIN Window Functions",
            "sql_analytics",
            ["sql", "cohort", "retention", "min_over", "product_analytics"],
            (
                "Constructing user retention curves in a single SQL pass starts by deriving each "
                "user's acquisition date using `MIN(activity_date) OVER (PARTITION BY user_id) "
                "AS cohort_date`. Subtracting `cohort_date` from `activity_date` yields `day_n` "
                "(or `week_n`), and grouping by `(cohort_date, day_n)` computes `COUNT(DISTINCT "
                "user_id)` divided by cohort size (`COUNT(DISTINCT user_id) FILTER (WHERE day_n = 0)` "
                "or `MAX(active_users) OVER (PARTITION BY cohort_date)`). Ensure bots and "
                "internal test accounts are filtered prior to cohort assignment."
            ),
        ),
        (
            "doc_009",
            "Distribution Percentiles with NTILE, PERCENT_RANK, and CUME_DIST",
            "sql_analytics",
            ["sql", "ntile", "percent_rank", "cume_dist", "quantiles"],
            (
                "SQL offers three complementary distribution window functions: `NTILE(N)` "
                "partitions ordered rows into `N` nearly equal buckets (e.g., `NTILE(4)` for "
                "revenue quartiles), `PERCENT_RANK()` computes `(rank - 1) / (total_rows - 1)` "
                "ranging from 0 to 1, and `CUME_DIST()` returns the fraction of rows less than "
                "or equal to the current row (`count_le / total_rows`). Note that `NTILE` may "
                "split tied values across adjacent buckets, whereas `CUME_DIST` treats ties identically."
            ),
        ),
        (
            "doc_010",
            "Read-Only SQLite Analytics Patterns and Safe Division Guards",
            "sql_analytics",
            ["sql", "sqlite", "nullif", "coalesce", "cte"],
            (
                "Analytical queries executed against `structured_metrics.db` run in strict "
                "read-only mode (`SELECT` and `WITH` CTEs only). Always protect ratio metrics "
                "against zero-denominator errors using `NULLIF(denominator, 0)`—for example, "
                "`ROUND(SUM(revenue_usd) * 1.0 / NULLIF(SUM(sessions), 0), 4)`. Cast integer "
                "counts with `* 1.0` in SQLite before division to avoid silent integer truncation, "
                "and wrap optional fields with `COALESCE(col, 0)` when computing segment totals."
            ),
        ),
        (
            "doc_011",
            "Point-in-Time Feature Joins Without Future Leakage",
            "sql_analytics",
            ["sql", "point_in_time", "feature_store", "leakage", "asof_join"],
            (
                "Joining slowly changing feature snapshots to prediction timestamps requires "
                "point-in-time correctness so features computed after the label timestamp never "
                "leak into training rows. Express an ASOF join in standard SQL by joining on "
                "`label.entity_id = feat.entity_id AND feat.updated_at <= label.prediction_ts`, "
                "then ranking `ROW_NUMBER() OVER (PARTITION BY label.row_id ORDER BY "
                "feat.updated_at DESC) = 1`. Unbounded temporal joins without a lookback horizon "
                "(`feat.updated_at >= datetime(label.prediction_ts, '-30 days')`) degrade scan latency."
            ),
        ),
        (
            "doc_012",
            "Handling Missing Dates with Calendar Spines in KPI Rollups",
            "sql_analytics",
            ["sql", "calendar_spine", "coalesce", "daily_kpis", "time_series"],
            (
                "Computing 7-day rolling revenue or conversion averages over sparse segments "
                "fails if missing days are absent from the table, because `ROWS BETWEEN 6 "
                "PRECEDING AND CURRENT ROW` spans more than 7 calendar days across gaps. "
                "Generate a continuous date spine via a recursive CTE (`WITH RECURSIVE dates(d) "
                "AS (...)`), `CROSS JOIN` with distinct segments (`web`, `ios`, `android`), and "
                "`LEFT JOIN daily_kpis` using `COALESCE(revenue_usd, 0.0)` before applying window frames."
            ),
        ),
        # --- A/B Testing (14 docs: doc_013 .. doc_026) ---
        (
            "doc_013",
            "Sample Ratio Mismatch (SRM): Detection, Chi-Square Test, and Invalidation",
            "ab_testing",
            ["srm", "ab_testing", "chi_square", "experimentation", "validity"],
            (
                "Sample Ratio Mismatch (SRM) occurs when the observed ratio of users assigned "
                "to control vs treatment significantly deviates from the configured allocation "
                "(e.g., 50/50 split). Detect SRM using Pearson's chi-square goodness-of-fit test "
                "(`scipy.stats.chisquare([n_ctrl, n_treat], f_exp=[N * p, N * (1 - p)])`). Any "
                "experiment with `srm_p_value < 0.001` is automatically flagged `invalidate_srm` "
                "because treatment effect estimates become biased by asymmetric telemetry loss, "
                "redirect latency drops, bot-filtering disparity, or hash-salt collisions."
            ),
        ),
        (
            "doc_014",
            "CUPED Variance Reduction Using Pre-Experiment Covariates",
            "ab_testing",
            ["cuped", "variance_reduction", "ab_testing", "covariate", "statistics"],
            (
                "CUPED (Controlled-experiment Using Pre-Experiment Data) reduces metric variance "
                "and accelerates experiment sensitivity without introducing bias. Given an outcome "
                "metric Y and a pre-experiment covariate X (such as the same metric measured over "
                "the 14 days prior to randomization), define the adjusted metric as "
                "`Y_cuped = Y - theta * (X - mean(X))`, where `theta = Cov(Y, X) / Var(X)` pooled "
                "across arms. CUPED shrinks variance by a factor of `1 - rho^2` (where `rho = "
                "Corr(X, Y)`). Crucially, X must be strictly independent of treatment assignment."
            ),
        ),
        (
            "doc_015",
            "Designing the Overall Evaluation Criterion (OEC)",
            "ab_testing",
            ["oec", "ab_testing", "metrics", "goodhart", "north_star"],
            (
                "The Overall Evaluation Criterion (OEC) is a single composite metric guiding "
                "automated ship/hold/reject decisions in online controlled experiments. A sound "
                "OEC captures long-term customer value—combining short-term conversion or search "
                "success with retention proxies and latency/quality penalties—rather than pure "
                "click volume. Optimizing naive click-through rate alone violates Goodhart's Law "
                "by rewarding clickbait and degrade-then-bounce UI patterns. Every OEC must be "
                "paired with hard guardrail thresholds."
            ),
        ),
        (
            "doc_016",
            "Twyman's Law and Experimentation Sanity-Check Protocol",
            "ab_testing",
            ["twymans_law", "ab_testing", "diagnostics", "outliers", "instrumentation"],
            (
                "Twyman's Law states: 'Any figure that looks interesting or different is usually "
                "wrong.' When an online A/B experiment reports an unusually large lift (such as "
                "+15% conversion on a minor UI tweak), assume an instrumentation defect before "
                "celebrating. Mandatory Twyman checks include: (1) verifying SRM (`p >= 0.001`), "
                "(2) inspecting top-0.1% outlier users or scraper bots, (3) checking segment parity "
                "across web/ios/android, (4) verifying logging fire rates on the treatment build, "
                "and (5) confirming pre-period A/A balance."
            ),
        ),
        (
            "doc_017",
            "Sequential Testing, Alpha Inflation, and Always-Valid Inference",
            "ab_testing",
            ["sequential_testing", "peeking", "alpha_spending", "msprt", "ab_testing"],
            (
                "Repeatedly checking a fixed-horizon p-value every day and stopping early when "
                "`p < 0.05` inflates the false positive rate from 5% to over 25% over a two-week "
                "run—known as the peeking problem. Mitigate peeking with either group-sequential "
                "alpha-spending boundaries (O'Brien-Fleming or Pocock schedules at planned interim "
                "looks) or always-valid mixture Sequential Probability Ratio Tests (mSPRT) that "
                "maintain Type-I error control at arbitrary stopping times."
            ),
        ),
        (
            "doc_018",
            "Diagnosing Novelty and Primacy Effects in Product Launches",
            "ab_testing",
            ["novelty_effect", "primacy_effect", "ab_testing", "cohorts", "decay"],
            (
                "A novelty effect occurs when existing users click a prominent new feature out of "
                "curiosity, causing an initial treatment lift that decays toward zero over weeks. "
                "Conversely, a primacy effect hurts short-term treatment metrics because power users' "
                "muscle memory is disrupted by layout changes before recovering. Separate these "
                "transient dynamics from steady-state impact by plotting daily treatment effect "
                "stratified by user tenure and days since first experiment exposure."
            ),
        ),
        (
            "doc_019",
            "Multiple Testing Correction: Bonferroni vs Benjamini-Hochberg FDR",
            "ab_testing",
            ["multiple_testing", "bonferroni", "fdr", "benjamini_hochberg", "ab_testing"],
            (
                "Testing k variants or 20 secondary metrics at alpha = 0.05 yields an expected "
                "1 false positive per 20 null tests. Bonferroni controls the Family-Wise Error "
                "Rate (FWER) by tightening the significance cutoff to `alpha / k`, which becomes "
                "overly conservative as k grows. For exploratory metric scorecards, apply the "
                "Benjamini-Hochberg procedure to control False Discovery Rate (FDR): sort p-values "
                "`p_(1) <= ... <= p_(m)` and find the largest i where `p_(i) <= (i / m) * q`."
            ),
        ),
        (
            "doc_020",
            "Ratio Metrics Variance via Delta Method and Linearization",
            "ab_testing",
            ["ratio_metrics", "delta_method", "linearization", "ab_testing", "ctr"],
            (
                "In user-randomized experiments, session-level or impression-level ratio metrics "
                "like CTR (`SUM(clicks) / SUM(impressions)`) violate the independence assumption "
                "of a naive binomial z-test because one user contributes correlated impressions. "
                "Compute valid standard errors using the bivariate Delta Method over user-level "
                "totals `(C_u, I_u)` or apply Taylor linearization: `L_u = C_u - R_ctrl * I_u`, "
                "which converts the ratio into an i.i.d. user-level metric compatible with CUPED."
            ),
        ),
        (
            "doc_021",
            "Network Interference, Cluster Randomization, and Switchback Designs",
            "ab_testing",
            ["network_effects", "sutva", "cluster_randomization", "switchback", "ab_testing"],
            (
                "User-level randomization assumes SUTVA (Stable Unit Treatment Value Assumption), "
                "meaning one user's treatment does not affect another's outcome. In two-sided "
                "marketplaces, ride-sharing dispatch, or social feeds, control and treatment users "
                "compete for shared inventory, causing cannibalization bias. Address network "
                "interference using ego-cluster randomization over graph communities or temporal "
                "switchback experiments alternating global treatment and control across time blocks."
            ),
        ),
        (
            "doc_022",
            "Statistical Power Analysis and Minimum Detectable Effect (MDE)",
            "ab_testing",
            ["mde", "power", "sample_size", "ab_testing", "statistics"],
            (
                "Before launching an A/B test, size the runtime using Minimum Detectable Effect "
                "(MDE), standard error, significance level alpha (typically 0.05), and power "
                "1 - beta (typically 0.80). For a two-arm equal split, required sample size per "
                "arm is approximately `n = 16 * variance / delta^2`. Halving the MDE requires "
                "4x the traffic. Applying CUPED reduces effective variance by `(1 - rho^2)`, "
                "allowing smaller MDE detection without extending experiment duration."
            ),
        ),
        (
            "doc_023",
            "Triggering Analysis and Intent-to-Treat vs Per-Protocol Bias",
            "ab_testing",
            ["triggering", "itt", "per_protocol", "selection_bias", "ab_testing"],
            (
                "Evaluating a localized feature (like checkout coupon validation) across all "
                "homepage visitors dilutes statistical power with unexposed users. Triggered "
                "analysis restricts the denominator to users who actually reach the trigger point, "
                "provided the trigger condition itself is identically defined and unaffected by "
                "treatment. Filtering post-assignment on treatment-dependent behavior (per-protocol) "
                "introduces severe selection bias; preserve Intent-to-Treat (ITT) across triggered cohorts."
            ),
        ),
        (
            "doc_024",
            "Guardrail Metrics and Non-Inferiority Shipping Gates",
            "ab_testing",
            ["guardrails", "latency", "non_inferiority", "ab_testing", "release_gate"],
            (
                "Even when an experiment achieves a statistically significant OEC lift, shipping "
                "requires passing all guardrail metrics: p95 API latency degradation < +15 ms, "
                "zero-result search rate non-inferiority margin <= +0.3 pp, client crash rate "
                "increase <= +0.05%, and HTTP_429_QUOTA error rate within SLA. Model guardrails "
                "using one-sided non-inferiority confidence intervals so degraded reliability "
                "blocks rollout even on noisy positive revenue fluctuations."
            ),
        ),
        (
            "doc_025",
            "A/A Testing and P-Value Uniformity Diagnostics",
            "ab_testing",
            ["aa_test", "uniformity", "ks_test", "telemetry", "ab_testing"],
            (
                "Running periodic A/A experiments—where control and treatment serve identical "
                "experiences—validates bucketing randomness, variance estimators, and telemetry "
                "pipelines. Under a properly calibrated null hypothesis, p-values across 1,000 "
                "simulated or sliced A/A tests follow a Uniform(0, 1) distribution, verified via "
                "a Kolmogorov-Smirnov test, and roughly 5% fall below 0.05. Heavy clustering near "
                "0 indicates underestimated variance (e.g., clustered sessions) or bucketing bugs."
            ),
        ),
        (
            "doc_026",
            "Simpson's Paradox and Platform-Stratified Treatment Effects",
            "ab_testing",
            ["simpsons_paradox", "stratification", "heterogeneous_effects", "ab_testing"],
            (
                "Simpson's Paradox arises in experiments when aggregate conversion moves opposite "
                "to every individual segment (`web`, `ios`, `android`) due to imbalanced segment "
                "weights across variants or time-varying traffic shifts. Always inspect stratified "
                "estimates with fixed post-stratification weights (`sum_s w_s * lift_s`) and "
                "verify consistent allocation ratios inside each platform stratum to confirm "
                "aggregate lifts are not artifacts of traffic composition drift."
            ),
        ),
        # --- ML Metrics & Losses (12 docs: doc_027 .. doc_038) ---
        (
            "doc_027",
            "Why PR-AUC Beats ROC-AUC Under Severe Class Imbalance",
            "ml_metrics",
            ["pr_auc", "roc_auc", "class_imbalance", "precision_recall", "fraud"],
            (
                "In highly imbalanced binary classification such as fraud detection or rare "
                "click prediction (where positive prevalence is 0.1% to 1%), ROC-AUC can exceed "
                "0.95 even when precision is unusable because the false positive rate `FP / (FP + TN)` "
                "is diluted by millions of true negatives. PR-AUC (Area Under the Precision-Recall "
                "Curve / Average Precision) ignores true negatives, directly measuring precision "
                "across recall thresholds. A random classifier achieves PR-AUC equal to the "
                "positive class prevalence `p`, making PR-AUC far more discriminative."
            ),
        ),
        (
            "doc_028",
            "Asymmetric Focal Loss for Rare Positive Classification",
            "ml_metrics",
            ["asymmetric_focal_loss", "focal_loss", "class_imbalance", "loss_function"],
            (
                "Asymmetric Focal Loss (ASL) extends standard Focal Loss by decoupling the "
                "focusing exponents for positive (`gamma_plus`) and negative (`gamma_minus`) "
                "samples, typically setting `gamma_plus = 0` or `1` while `gamma_minus = 4`, "
                "alongside a probability margin shift `m` for hard negatives (`p_m = max(p - m, 0)`). "
                "This prevents rare positive gradients from being overly attenuated while heavily "
                "down-weighting easy negatives and discarding suspected mislabeled negative noise, "
                "boosting PR-AUC on imbalanced datasets."
            ),
        ),
        (
            "doc_029",
            "Focal Loss vs Class-Weighted Binary Cross-Entropy",
            "ml_metrics",
            ["focal_loss", "cross_entropy", "hard_examples", "ml_metrics"],
            (
                "Standard Binary Cross-Entropy weights all examples equally, allowing abundant "
                "easy negatives to overwhelm gradient updates. Static `pos_weight` scaling lifts "
                "recall but frequently degrades precision and calibration on easy negatives. "
                "Focal Loss introduces the modulating factor `(1 - p_t)^gamma` multiplied by "
                "`-alpha_t * log(p_t)`, smoothly collapsing loss contribution from well-classified "
                "examples (`p_t > 0.9`) so training concentrates capacity on boundary samples."
            ),
        ),
        (
            "doc_030",
            "Model Probability Calibration: ECE, Brier Score, and Platt Scaling",
            "ml_metrics",
            ["calibration", "ece", "brier_score", "platt_scaling", "isotonic"],
            (
                "Ranking metrics like ROC-AUC and PR-AUC evaluate ordering, not whether predicted "
                "probabilities match true empirical frequencies. Expected Calibration Error (ECE) "
                "bins predictions into M intervals and computes the weighted average `|acc(b) - "
                "conf(b)|`, while Brier Score measures mean squared error `(p_i - y_i)^2`. When "
                "focal loss or tree boosting compresses probabilities away from 0 and 1, fit "
                "Platt Scaling (logistic regression on logits) or Isotonic Regression on a held-out "
                "calibration split to restore well-calibrated risk scores."
            ),
        ),
        (
            "doc_031",
            "Information Retrieval Evaluation: Recall@k, MRR@k, and NDCG@k",
            "ml_metrics",
            ["recall_at_k", "mrr", "ndcg", "retrieval_metrics", "rag_eval"],
            (
                "Evaluating RAG retrieval pipelines requires rank-aware metrics: Recall@k "
                "measures the fraction of queries where gold documents appear within the top k "
                "results; Mean Reciprocal Rank (MRR@k) averages `1 / rank_first_relevant` to "
                "reward placing the exact answer at position 1; Normalized Discounted Cumulative "
                "Gain (NDCG@k) weights graded relevance `rel_i` by `1 / log2(i + 1)` divided by "
                "the ideal DCG. Pairwise evaluation between Dense Control and Hybrid RRF Treatment "
                "should compare Recall@5 and MRR@10 on fixed query sets."
            ),
        ),
        (
            "doc_032",
            "Reciprocal Rank Fusion (RRF): Scale-Invariant Hybrid Ranking",
            "ml_metrics",
            ["rrf", "hybrid_search", "bm25", "faiss", "ranking"],
            (
                "Reciprocal Rank Fusion combines heterogeneous rankers—such as sparse BM25 scores "
                "(unbounded positive floats) and dense cosine similarity (bounded in [-1, 1])—"
                "without requiring fragile score calibration. For document d, RRF sums "
                "`1 / (k + rank_dense(d)) + 1 / (k + rank_bm25(d))` with smoothing constant `k = 60`. "
                "Because `k = 60` dampens top-rank outliers while rewarding consensus across lexical "
                "and semantic retrievers, Hybrid RRF improves recall on both conceptual and exact-code queries."
            ),
        ),
        (
            "doc_033",
            "Dense Bi-Encoders, L2 Normalization, and FAISS IndexFlatIP",
            "ml_metrics",
            ["faiss", "indexflatip", "all-minilm-l6-v2", "cosine_similarity", "embeddings"],
            (
                "The `all-MiniLM-L6-v2` sentence transformer maps text into 384-dimensional dense "
                "vectors. When vectors u and v are L2-normalized (`||u||_2 = ||v||_2 = 1`) via "
                "`faiss.normalize_L2`, their Euclidean dot product `u . v` equals exact cosine "
                "similarity. Storing normalized embeddings in `faiss.IndexFlatIP(384)` provides "
                "deterministic exact nearest-neighbor cosine search with zero quantization error, "
                "ideal for offline knowledge bases up to hundreds of thousands of chunks."
            ),
        ),
        (
            "doc_034",
            "BM25 Lexical Scoring and Exact-Token Precision",
            "ml_metrics",
            ["bm25", "lexical_search", "tfidf", "error_codes", "rag"],
            (
                "Okapi BM25 scores documents using inverse document frequency (IDF), saturated "
                "term frequency controlled by `k1` (typically 1.2–1.5), and document-length "
                "normalization controlled by `b` (typically 0.75). Unlike dense bi-encoders that "
                "compress rare tokens into subword averages, BM25 assigns high IDF weights to "
                "exact identifiers like `ERR_OOM_409`, `HTTP_429_QUOTA`, `CUPED`, and `PR-AUC`, "
                "preventing semantic drift when exact technical codes appear in queries."
            ),
        ),
        (
            "doc_035",
            "Preventing Temporal and Target Leakage in ML Validation",
            "ml_metrics",
            ["data_leakage", "temporal_split", "validation", "ml_engineering"],
            (
                "Random k-fold cross-validation leaks future behavioral patterns when rows are "
                "time-correlated user events, inflating offline PR-AUC while failing in production. "
                "Enforce strict out-of-time validation splits (`train < t_split <= test`), fit "
                "scalers, target encoders, and missing-value imputers exclusively on training folds, "
                "and audit high-importance features for post-event timestamps or proxy IDs."
            ),
        ),
        (
            "doc_036",
            "Monitoring Covariate Shift with PSI and Kolmogorov-Smirnov Tests",
            "ml_metrics",
            ["psi", "drift", "ks_test", "monitoring", "mlops"],
            (
                "Population Stability Index (PSI) quantifies distribution shift between baseline "
                "training scores and live inference distributions: `PSI = sum((actual_i - expected_i) "
                "* ln(actual_i / expected_i))`. Standard operational thresholds classify `PSI < 0.10` "
                "as negligible drift, `0.10 <= PSI < 0.25` as moderate shift warranting review, "
                "and `PSI >= 0.25` as significant covariate shift triggering `ERR_DRIFT_207` and "
                "scheduled model retraining."
            ),
        ),
        (
            "doc_037",
            "Cost-Sensitive Decision Threshold Optimization",
            "ml_metrics",
            ["thresholding", "precision_recall", "utility", "classification"],
            (
                "Default 0.50 probability thresholds are rarely optimal under asymmetric business "
                "costs or class imbalance. Compute expected net utility across candidate thresholds "
                "tau on a calibrated validation set: `Utility(tau) = TP(tau) * benefit_tp - "
                "FP(tau) * review_cost - FN(tau) * miss_cost`. Under severe imbalance, optimal "
                "F1 or cost-minimizing thresholds often sit far below 0.50 unless probabilities "
                "are already prior-adjusted."
            ),
        ),
        (
            "doc_038",
            "Offline-to-Online Evaluation Gaps and Position Bias Correction",
            "ml_metrics",
            ["offline_eval", "position_bias", "ips", "counterfactual", "ranking"],
            (
                "Offline NDCG gains on historical click logs can fail online A/B tests due to "
                "position bias—users disproportionately click top-ranked slots regardless of "
                "relevance. Apply Inverse Propensity Scoring (IPS) using position propensities "
                "estimated from small randomization slices, and verify that retrieval improvements "
                "translate to downstream OEC lift without violating latency guardrails."
            ),
        ),
        # --- Error Runbooks (10 docs: doc_039 .. doc_048) ---
        (
            "doc_039",
            "ERR_OOM_409 Runbook: Out-Of-Memory in Window Sorts and Embedding Batches",
            "error_runbooks",
            ["ERR_OOM_409", "oom", "memory", "cuda", "window_functions", "runbook"],
            (
                "Error code `ERR_OOM_409` indicates a fatal worker or GPU out-of-memory abort "
                "during analytical SQL window sorting or dense embedding batch inference. Common "
                "causes: (1) window query missing `PARTITION BY`, forcing global shuffle onto one "
                "executor; (2) `SentenceTransformer.encode(..., batch_size=512)` exhausting 4 GB "
                "VRAM (e.g., RTX 2050) or container RAM limits. Mitigation: add explicit `PARTITION BY` "
                "keys and date predicates, lower embedding `batch_size` to 32 or 64, cast vectors to "
                "`float32`, call `torch.cuda.empty_cache()`, and fall back to CPU chunked encoding."
            ),
        ),
        (
            "doc_040",
            "HTTP_429_QUOTA Runbook: Upstream Quota Exhaustion and Backoff",
            "error_runbooks",
            ["HTTP_429_QUOTA", "rate_limit", "backoff", "jitter", "offline", "runbook"],
            (
                "Error code `HTTP_429_QUOTA` triggers when API requests exceed per-minute token "
                "or request-per-second quota ceilings on external inference or embedding gateways. "
                "Remediation steps: (1) respect the `Retry-After` response header before retrying; "
                "(2) implement truncated exponential backoff with full jitter (`sleep = random(0, "
                "min(cap, base * 2^attempt))`); (3) enforce client-side token-bucket rate limiting; "
                "(4) eliminate external embedding calls entirely by caching HuggingFace weights "
                "locally and serving `all-MiniLM-L6-v2` + SQLite 100% offline."
            ),
        ),
        (
            "doc_041",
            "ERR_SRM_102 Runbook: Experiment Telemetry Drop and Assignment Skew",
            "error_runbooks",
            ["ERR_SRM_102", "srm", "telemetry", "logging", "runbook"],
            (
                "`ERR_SRM_102` fires automatically when hourly experiment health checks detect "
                "`srm_p_value < 0.001` across assigned cohorts. Diagnostic playbook: (1) inspect "
                "exposure beacon delivery rates across `web`, `ios`, and `android`; (2) check if "
                "treatment introduces a client crash or redirect delay before the exposure event "
                "fires; (3) audit bot-filtering rules applied post-randomization; (4) mark the "
                "experiment `invalidate_srm` in `experiments` and block automated rollout."
            ),
        ),
        (
            "doc_042",
            "ERR_SQL_503 Runbook: Read-Only Sandbox Policy Violations and Scan Limits",
            "error_runbooks",
            ["ERR_SQL_503", "sql_security", "readonly", "sqlite", "runbook"],
            (
                "`ERR_SQL_503` records blocked or timed-out analytics queries inside the MCP SQL "
                "sandbox. The FastMCP `validate_readonly_sql` validator rejects any statement "
                "containing `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `PRAGMA`, `ATTACH`, "
                "`VACUUM`, or multi-statement `;` payloads before reaching SQLite. Valid queries "
                "that still hit `ERR_SQL_503` typically stem from accidental Cartesian joins "
                "missing join predicates or unindexed full-table self-joins."
            ),
        ),
        (
            "doc_043",
            "ERR_FEAT_304 Runbook: Feature Store Staleness and Point-in-Time Skew",
            "error_runbooks",
            ["ERR_FEAT_304", "feature_store", "staleness", "skew", "runbook"],
            (
                "`ERR_FEAT_304` alerts when online inference features lag behind streaming SLA "
                "(staleness > 15 minutes) or diverge from offline training distributions. Check "
                "consumer lag on feature materialization workers, verify clock synchronization "
                "between event producers and Redis/SQLite feature tables, and backfill missing "
                "rolling aggregates using `COALESCE` defaults."
            ),
        ),
        (
            "doc_044",
            "ERR_DRIFT_207 Runbook: Feature Distribution Shift and Calibration Decay",
            "error_runbooks",
            ["ERR_DRIFT_207", "psi", "calibration", "drift", "runbook"],
            (
                "`ERR_DRIFT_207` is emitted by scheduled model monitors when `PSI >= 0.25` on "
                "top features or Expected Calibration Error (`ece_calibration`) exceeds 0.05 on "
                "recent labeled traffic. Immediate triage: inspect upstream schema or enum changes "
                "(e.g., new platform segments or NULL spikes), re-fit Platt Scaling calibration on "
                "recent validation data, and trigger a fresh `model_runs` retraining candidate."
            ),
        ),
        (
            "doc_045",
            "HTTP_504_GATEWAY Runbook: Retrieval Timeout and BM25 Fallback",
            "error_runbooks",
            ["HTTP_504_GATEWAY", "timeout", "bm25", "circuit_breaker", "runbook"],
            (
                "`HTTP_504_GATEWAY` signals that downstream dense encoding or vector search "
                "exceeded the 2,000 ms latency budget. Circuit-breaker policy automatically "
                "routes queries to pure BM25 lexical retrieval (`bm25_index.pkl`) while shedding "
                "non-critical reranking stages until p95 latency stabilizes below 100 ms."
            ),
        ),
        (
            "doc_046",
            "ERR_INDEX_412 Runbook: FAISS Vector Count and Corpus Desynchronization",
            "error_runbooks",
            ["ERR_INDEX_412", "faiss", "bm25", "ingestion", "runbook"],
            (
                "`ERR_INDEX_412` occurs when `faiss.index.ntotal` disagrees with the row count "
                "of `data/corpus_docs.jsonl` or `artifacts/bm25_index.pkl`, usually caused by partial "
                "index writes or out-of-band document edits. Resolution: run `python ingestion/build_index.py` "
                "to deterministically regenerate `corpus_docs.jsonl`, `bm25_index.pkl`, and `faiss.index` "
                "from a single synchronized snapshot."
            ),
        ),
        (
            "doc_047",
            "ERR_TOK_118 Runbook: Prompt Context Budget Overflow in RAG Synthesis",
            "error_runbooks",
            ["ERR_TOK_118", "context_window", "chunking", "rag", "runbook"],
            (
                "`ERR_TOK_118` occurs when concatenated `hybrid_search` snippets plus large "
                "`sql_query` table outputs exceed the local LLM context window. Enforce strict "
                "`top_k <= 5` defaults on `hybrid_search`, cap SQL result rows at 200, and keep "
                "corpus documents concise (100–250 words per chunk) before passing context to synthesis."
            ),
        ),
        (
            "doc_048",
            "ERR_CUDA_701 Runbook: GPU Execution Failure and CPU Fallback",
            "error_runbooks",
            ["ERR_CUDA_701", "cuda", "gpu", "pytorch", "cpu_fallback", "runbook"],
            (
                "`ERR_CUDA_701` captures CUDA device initialization or kernel launch failures "
                "under driver mismatch or VRAM contention. The ingestion and dense retrieval "
                "pipeline checks `torch.cuda.is_available()` automatically, logs the active device, "
                "and supports deterministic CPU fallback (`device='cpu'`) with identical L2-normalized "
                "float32 embeddings."
            ),
        ),
        # --- Platform Architecture (6 docs: doc_049 .. doc_054) ---
        (
            "doc_049",
            "Hybrid RAG + FastMCP Analytics Architecture Overview",
            "platform_architecture",
            ["architecture", "hybrid_rag", "fastmcp", "offline", "pipeline"],
            (
                "The `hybrid-rag-mcp-eval` platform operates 100% offline across four decoupled "
                "layers: (1) deterministic ingestion (`ingestion/build_index.py`) generating "
                "corpus JSONL, SQLite metrics DB, eval benchmark, BM25 index, and FAISS IndexFlatIP; "
                "(2) Variant A Control (`retrieval/dense.py`) pure dense retrieval; (3) Variant B "
                "Treatment (`retrieval/hybrid_rrf.py`) combining BM25 + FAISS via RRF (k=60); and "
                "(4) a local FastMCP server (`mcp_server/server.py`) exposing verified tools."
            ),
        ),
        (
            "doc_050",
            "FastMCP Analytics Tool Specifications and Contracts",
            "platform_architecture",
            ["fastmcp", "mcp_tools", "hybrid_search", "sql_query", "get_document_chunk"],
            (
                "The FastMCP server exposes exactly three analytics tools: "
                "`hybrid_search(query, top_k=5)` returning ranked document chunks with RRF scores "
                "and per-ranker ranks; `sql_query(query)` executing validated read-only SQL "
                "against `data/structured_metrics.db`; and `get_document_chunk(doc_id)` fetching "
                "full document metadata and text by exact `doc_id` for verifiable citation lookup."
            ),
        ),
        (
            "doc_051",
            "Structured Metrics SQLite Warehouse Schema Reference",
            "platform_architecture",
            ["sqlite", "schema", "experiments", "model_runs", "daily_kpis"],
            (
                "`data/structured_metrics.db` contains three analytical tables: "
                "(1) `experiments` (`experiment_id`, `name`, `team`, `start_date`, `end_date`, "
                "`status`, `control_users`, `treatment_users`, `expected_split`, `srm_p_value`, "
                "`primary_metric`, `control_mean`, `treatment_mean`, `relative_lift_pct`, "
                "`cuped_variance_reduction_pct`, `p_value`, `decision`); "
                "(2) `model_runs` (`run_id`, `model_name`, `task_type`, `loss_function`, "
                "`dataset_split`, `pr_auc`, `roc_auc`, `f1_score`, `recall_at_5`, `mrr_at_10`, "
                "`ece_calibration`, `p95_latency_ms`, `gpu_memory_mb`, `status`, `error_code`, `run_date`); "
                "(3) `daily_kpis` (`kpi_date`, `segment`, `dau`, `sessions`, `search_queries`, "
                "`zero_result_rate`, `conversion_rate`, `revenue_usd`, `p95_api_latency_ms`, `error_429_count`)."
            ),
        ),
        (
            "doc_052",
            "Defense-in-Depth Read-Only SQL Enforcement",
            "platform_architecture",
            ["sql_security", "validate_readonly_sql", "authorizer", "injection"],
            (
                "Read-only SQL protection combines three independent layers: (1) lexical and "
                "structural parsing in `validate_readonly_sql`, stripping comments and string "
                "literals before rejecting `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, "
                "`PRAGMA`, `ATTACH`, `VACUUM`, `CREATE`, `REPLACE`, and multi-statement `;` "
                "payloads while permitting only `SELECT` or `WITH` queries; (2) SQLite URI "
                "`?mode=ro` read-only file open; and (3) `sqlite3.Connection.set_authorizer` "
                "denying all non-read operations inside the SQLite C engine."
            ),
        ),
        (
            "doc_053",
            "Grounded Refusal Policy for Unanswerable Analytics Queries",
            "platform_architecture",
            ["refusal", "hallucination", "grounding", "evaluation"],
            (
                "An evaluation benchmark includes unanswerable refusal-trap queries alongside "
                "RAG and SQL queries. When a user requests nonexistent database tables, missing "
                "platform segments, undocumented error codes, private credentials, external "
                "competitor numbers, or future financial forecasts absent from `corpus_docs.jsonl` "
                "and `structured_metrics.db`, the agent must explicitly abstain and report the "
                "missing evidence rather than fabricating metrics or citations."
            ),
        ),
        (
            "doc_054",
            "Local Offline Model Selection: Why all-MiniLM-L6-v2",
            "platform_architecture",
            ["all-minilm-l6-v2", "offline", "embeddings", "latency"],
            (
                "`all-MiniLM-L6-v2` is a compact 6-layer MiniLM sentence transformer producing "
                "384-dimensional embeddings at ~22M parameters (~90 MB footprint). It encodes "
                "queries in under 15 ms on CPU and sub-5 ms on laptop GPUs, caches locally in "
                "HuggingFace hub storage with `local_files_only=True` for air-gapped offline "
                "inference, and pairs cleanly with BM25 lexical matching."
            ),
        ),
        # --- Data Governance (6 docs: doc_055 .. doc_060) ---
        (
            "doc_055",
            "Experiment Governance and Decision Rubric",
            "data_governance",
            ["governance", "experiments", "ship", "invalidate_srm", "decision"],
            (
                "Experiment outcomes in the `experiments` table follow four strict states: "
                "`invalidate_srm` whenever `srm_p_value < 0.001`; `ship` when SRM passes, "
                "`p_value < 0.05`, positive `relative_lift_pct`, and all guardrails hold; "
                "`hold` when directional results remain inconclusive (`p_value >= 0.05`) or need "
                "longer CUPED accumulation; and `reject` when primary metrics or guardrails regress."
            ),
        ),
        (
            "doc_056",
            "ML Model Promotion Gates Across Classification and Retrieval",
            "data_governance",
            ["governance", "model_runs", "pr_auc", "ece", "sla"],
            (
                "Before promoting a candidate in `model_runs` to production, fraud/classification "
                "models must demonstrate `pr_auc >= 0.80`, `ece_calibration <= 0.03`, and "
                "`p95_latency_ms <= 50`. Retrieval rankers require `recall_at_5 >= 0.88` and "
                "`mrr_at_10 >= 0.80` on the offline benchmark without triggering `ERR_OOM_409` "
                "within a 4,096 MB GPU memory envelope."
            ),
        ),
        (
            "doc_057",
            "Daily KPI Metric Definitions and Segment Taxonomy",
            "data_governance",
            ["daily_kpis", "kpi_definitions", "segments", "zero_result_rate"],
            (
                "The `daily_kpis` table tracks daily product health exclusively across three "
                "official client segments: `web`, `ios`, and `android`. `zero_result_rate` "
                "measures the fraction of `search_queries` returning zero hits (target < 0.06); "
                "`conversion_rate` tracks sessions completing purchase; `p95_api_latency_ms` "
                "measures 95th-percentile search API duration; and `error_429_count` logs total "
                "`HTTP_429_QUOTA` throttling incidents per segment per day."
            ),
        ),
        (
            "doc_058",
            "Paired Offline Evaluation Protocol for Variant A vs Variant B",
            "data_governance",
            ["evaluation", "ab_comparison", "recall_at_5", "mrr", "eval_questions"],
            (
                "The benchmark file `data/eval_questions.jsonl` contains 45 deterministic "
                "evaluation cases split across 30 document-RAG questions (with gold `doc_ids`), "
                "8 read-only SQL metric questions (verified against `structured_metrics.db`), and "
                "7 unanswerable refusal traps. Comparing Variant A (`dense.py`) against Variant B "
                "(`hybrid_rrf.py`) on identical queries quantifies the Recall@k and MRR lift of RRF."
            ),
        ),
        (
            "doc_059",
            "Incident Postmortem Error Taxonomy and Code Registry",
            "data_governance",
            ["postmortem", "error_codes", "ERR_OOM_409", "HTTP_429_QUOTA", "taxonomy"],
            (
                "All engineering postmortems standardize uppercase error tokens (`ERR_OOM_409`, "
                "`HTTP_429_QUOTA`, `ERR_SRM_102`, `ERR_SQL_503`, `ERR_FEAT_304`, `ERR_DRIFT_207`, "
                "`HTTP_504_GATEWAY`, `ERR_INDEX_412`, `ERR_TOK_118`, `ERR_CUDA_701`) in document "
                "titles and tags so hybrid BM25 + FAISS search locates exact runbooks immediately "
                "during live incident triage."
            ),
        ),
        (
            "doc_060",
            "PII Exclusion and Privacy Compliance in Offline Analytics",
            "data_governance",
            ["privacy", "pii", "compliance", "security", "governance"],
            (
                "Neither `data/corpus_docs.jsonl` nor `data/structured_metrics.db` stores raw "
                "personally identifiable information (PII) or sensitive payment tables such as "
                "credit card numbers, passwords, API secrets, or personal contact records. "
                "All KPI metrics and experiment counts are pre-aggregated at the segment or "
                "experiment level, and requests for PII or credentials must be refused."
            ),
        ),
    ]

    assert len(raw_docs) == 60, f"Expected 60 docs, got {len(raw_docs)}"
    docs: list[dict[str, Any]] = []
    for doc_id, title, category, tags, text in raw_docs:
        docs.append(
            {
                "doc_id": doc_id,
                "title": title,
                "category": category,
                "tags": tags,
                "text": text,
                "source": (
                    "runbook_catalog"
                    if category == "error_runbooks"
                    else "internal_ds_handbook"
                ),
                "updated_at": "2026-10-31",
            }
        )
    return docs


def build_structured_metrics_db(db_path: Path = DB_PATH) -> None:
    """Deterministically build SQLite database with experiments, model_runs, and daily_kpis."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE experiments (
                experiment_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                team TEXT NOT NULL,
                start_date TEXT NOT NULL,
                end_date TEXT NOT NULL,
                status TEXT NOT NULL,
                control_users INTEGER NOT NULL,
                treatment_users INTEGER NOT NULL,
                expected_split REAL NOT NULL,
                srm_p_value REAL NOT NULL,
                primary_metric TEXT NOT NULL,
                control_mean REAL NOT NULL,
                treatment_mean REAL NOT NULL,
                relative_lift_pct REAL NOT NULL,
                cuped_variance_reduction_pct REAL NOT NULL,
                p_value REAL NOT NULL,
                decision TEXT NOT NULL
            );

            CREATE TABLE model_runs (
                run_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                task_type TEXT NOT NULL,
                loss_function TEXT NOT NULL,
                dataset_split TEXT NOT NULL,
                pr_auc REAL,
                roc_auc REAL,
                f1_score REAL,
                recall_at_5 REAL,
                mrr_at_10 REAL,
                ece_calibration REAL,
                p95_latency_ms REAL NOT NULL,
                gpu_memory_mb INTEGER NOT NULL,
                status TEXT NOT NULL,
                error_code TEXT,
                run_date TEXT NOT NULL
            );

            CREATE TABLE daily_kpis (
                kpi_date TEXT NOT NULL,
                segment TEXT NOT NULL,
                dau INTEGER NOT NULL,
                sessions INTEGER NOT NULL,
                search_queries INTEGER NOT NULL,
                zero_result_rate REAL NOT NULL,
                conversion_rate REAL NOT NULL,
                revenue_usd REAL NOT NULL,
                p95_api_latency_ms REAL NOT NULL,
                error_429_count INTEGER NOT NULL,
                PRIMARY KEY (kpi_date, segment)
            );
            """
        )

        # Deterministic 20 experiments
        experiment_specs = [
            ("EXP-001", "Semantic Query Expansion", "Search", "2026-08-01", "2026-08-15", "completed", 45120, 44980, 0.50, "oec_score", 0.412, 0.431, 31.2, 0.0042, "ship"),
            ("EXP-002", "Sticky Add-to-Cart Footer", "Checkout", "2026-08-05", "2026-08-19", "completed", 38400, 38510, 0.50, "conversion_rate", 0.0520, 0.0548, 28.4, 0.0110, "ship"),
            ("EXP-003", "Onboarding Checklist v2", "Growth", "2026-08-10", "2026-08-24", "completed", 29100, 29040, 0.50, "retention_7d", 0.341, 0.345, 22.1, 0.2410, "hold"),
            ("EXP-004", "Hybrid RRF Search Ranking", "Search", "2026-08-18", "2026-09-01", "completed", 61250, 61410, 0.50, "oec_score", 0.514, 0.547, 34.5, 0.0003, "ship"),
            ("EXP-005", "Cold-Start Collaborative Fallback", "Recommendations", "2026-08-20", "2026-09-03", "completed", 42010, 41950, 0.50, "ndcg_at_10", 0.621, 0.648, 29.8, 0.0021, "ship"),
            ("EXP-006", "Step-Up 3DS Friction Test", "Fraud", "2026-08-25", "2026-09-08", "completed", 33500, 33620, 0.50, "oec_score", 0.884, 0.871, 19.5, 0.0180, "reject"),
            ("EXP-007", "Checkout One-Click Banner", "Checkout", "2026-09-01", "2026-09-10", "aborted_srm", 52400, 47600, 0.50, "conversion_rate", 0.0510, 0.0604, 15.0, 0.0001, "invalidate_srm"),
            ("EXP-008", "Typo-Tolerant BM25 Stemmer", "Search", "2026-09-04", "2026-09-18", "completed", 55300, 55180, 0.50, "ndcg_at_10", 0.640, 0.644, 27.6, 0.1420, "hold"),
            ("EXP-009", "Express Apple Pay Priority", "Checkout", "2026-09-08", "2026-09-22", "completed", 41800, 41720, 0.50, "conversion_rate", 0.0532, 0.0561, 30.1, 0.0064, "ship"),
            ("EXP-010", "Email Digest Frequency Cap", "Growth", "2026-09-12", "2026-09-26", "completed", 48900, 49020, 0.50, "retention_7d", 0.352, 0.369, 25.4, 0.0085, "ship"),
            ("EXP-011", "Heavy Reranker Timeout Cut", "Search", "2026-09-15", "2026-09-29", "completed", 39200, 39110, 0.50, "oec_score", 0.538, 0.531, 31.8, 0.0320, "reject"),
            ("EXP-012", "Promo Modal Redesign", "Growth", "2026-09-18", "2026-09-27", "aborted_srm", 31200, 29450, 0.50, "conversion_rate", 0.0490, 0.0558, 18.2, 0.0002, "invalidate_srm"),
            ("EXP-013", "Session Context Boost", "Recommendations", "2026-09-20", "2026-10-04", "completed", 50400, 50550, 0.50, "oec_score", 0.489, 0.512, 36.2, 0.0009, "ship"),
            ("EXP-014", "Asymmetric Fraud Threshold", "Fraud", "2026-09-24", "2026-10-08", "completed", 36100, 36010, 0.50, "oec_score", 0.892, 0.916, 24.7, 0.0031, "ship"),
            ("EXP-015", "Feed Personalization v4", "Recommendations", "2026-09-28", "2026-10-10", "rolled_back", 44700, 44610, 0.50, "oec_score", 0.505, 0.494, 26.0, 0.0040, "reject"),
            ("EXP-016", "Faceted Filter Collapse", "Search", "2026-10-02", "2026-10-16", "completed", 46300, 46410, 0.50, "conversion_rate", 0.0540, 0.0545, 29.0, 0.3820, "hold"),
            ("EXP-017", "Guest Checkout Skip Auth", "Checkout", "2026-10-06", "2026-10-20", "completed", 53800, 53690, 0.50, "conversion_rate", 0.0528, 0.0572, 33.4, 0.0007, "ship"),
            ("EXP-018", "Cross-Sell Carousel Placement", "Recommendations", "2026-10-10", "2026-10-24", "completed", 40200, 40310, 0.50, "revenue_per_user", 14.20, 14.31, 21.5, 0.2950, "hold"),
            ("EXP-019", "Device Fingerprint Risk Gate", "Fraud", "2026-10-14", "2026-10-28", "completed", 35800, 35740, 0.50, "oec_score", 0.901, 0.923, 28.9, 0.0018, "ship"),
            ("EXP-020", "Instant Query Autocomplete", "Search", "2026-10-18", "2026-10-30", "running", 24500, 24430, 0.50, "oec_score", 0.544, 0.556, 35.1, 0.0640, "hold"),
        ]

        exp_rows = []
        for (
            exp_id,
            name,
            team,
            start_d,
            end_d,
            status,
            ctrl_n,
            treat_n,
            split,
            metric,
            ctrl_m,
            treat_m,
            cuped_vr,
            p_val,
            decision,
        ) in experiment_specs:
            total = ctrl_n + treat_n
            _, srm_p = chisquare([ctrl_n, treat_n], f_exp=[total * split, total * (1.0 - split)])
            rel_lift = round(((treat_m - ctrl_m) / ctrl_m) * 100.0, 4)
            exp_rows.append(
                (
                    exp_id,
                    name,
                    team,
                    start_d,
                    end_d,
                    status,
                    ctrl_n,
                    treat_n,
                    split,
                    float(srm_p),
                    metric,
                    ctrl_m,
                    treat_m,
                    rel_lift,
                    cuped_vr,
                    p_val,
                    decision,
                )
            )

        cur.executemany(
            """
            INSERT INTO experiments VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            exp_rows,
        )

        # Deterministic 24 model_runs
        model_run_rows = [
            ("RUN-001", "fraud_xgb_bce_v1", "classification", "binary_crossentropy", "test", 0.715, 0.946, 0.682, None, None, 0.039, 14.2, 512, "succeeded", None, "2026-09-02"),
            ("RUN-002", "fraud_focal_std_v2", "classification", "focal_loss", "test", 0.784, 0.958, 0.731, None, None, 0.044, 15.1, 640, "succeeded", None, "2026-09-06"),
            ("RUN-003", "fraud_focal_asym_v3", "classification", "asymmetric_focal_loss", "test", 0.842, 0.968, 0.794, None, None, 0.018, 16.4, 768, "succeeded", None, "2026-09-10"),
            ("RUN-004", "churn_logreg_cal_v1", "classification", "binary_crossentropy", "test", 0.692, 0.881, 0.648, None, None, 0.012, 4.8, 256, "succeeded", None, "2026-09-12"),
            ("RUN-005", "churn_focal_asym_v2", "classification", "asymmetric_focal_loss", "test", 0.761, 0.904, 0.718, None, None, 0.021, 9.5, 512, "succeeded", None, "2026-09-15"),
            ("RUN-006", "abuse_mlp_bce_v1", "classification", "binary_crossentropy", "validation", 0.644, 0.912, 0.602, None, None, 0.047, 11.3, 1024, "succeeded", None, "2026-09-18"),
            ("RUN-007", "abuse_focal_asym_v2", "classification", "asymmetric_focal_loss", "validation", 0.798, 0.949, 0.752, None, None, 0.024, 12.1, 1024, "succeeded", None, "2026-09-20"),
            ("RUN-008", "rag_bm25_baseline", "retrieval", "bm25_lexical", "offline_eval", None, None, None, 0.800, 0.742, None, 3.2, 128, "succeeded", None, "2026-09-22"),
            ("RUN-009", "rag_dense_bge_small", "retrieval", "info_nce", "offline_eval", None, None, None, 0.785, 0.715, None, 19.6, 1280, "succeeded", None, "2026-09-24"),
            ("RUN-010", "rag_rerank_cross_enc", "ranking", "pairwise_hinge", "offline_eval", None, None, None, 0.900, 0.851, None, 84.5, 3072, "succeeded", None, "2026-09-26"),
            ("RUN-011", "embed_batch512_oversize", "retrieval", "info_nce", "offline_eval", None, None, None, None, None, None, 0.0, 4096, "failed_oom", "ERR_OOM_409", "2026-09-28"),
            ("RUN-012", "fraud_focal_asym_calib", "classification", "asymmetric_focal_loss", "validation", 0.836, 0.965, 0.788, None, None, 0.015, 16.8, 768, "succeeded", None, "2026-10-01"),
            ("RUN-013", "recs_two_tower_v1", "ranking", "info_nce", "test", None, None, None, 0.812, 0.748, None, 21.0, 2048, "succeeded", None, "2026-10-03"),
            ("RUN-014", "recs_two_tower_v2", "ranking", "pairwise_hinge", "test", None, None, None, 0.854, 0.792, None, 23.4, 2304, "succeeded", None, "2026-10-05"),
            ("RUN-015", "bot_detector_bce_v1", "classification", "binary_crossentropy", "test", 0.731, 0.938, 0.695, None, None, 0.032, 8.7, 512, "succeeded", None, "2026-10-08"),
            ("RUN-016", "reranker_api_sync_v2", "ranking", "pairwise_hinge", "offline_eval", None, None, None, None, None, None, 0.0, 512, "throttled_429", "HTTP_429_QUOTA", "2026-10-10"),
            ("RUN-017", "bot_detector_focal_v2", "classification", "focal_loss", "test", 0.779, 0.951, 0.742, None, None, 0.028, 9.2, 512, "succeeded", None, "2026-10-12"),
            ("RUN-018", "search_ltr_lambdamart", "ranking", "pairwise_hinge", "test", None, None, None, 0.889, 0.824, None, 17.5, 1024, "succeeded", None, "2026-10-14"),
            ("RUN-019", "rag_dense_minilm_v1", "retrieval", "info_nce", "offline_eval", None, None, None, 0.767, 0.692, None, 18.4, 1152, "succeeded", None, "2026-10-16"),
            ("RUN-020", "rag_hybrid_rrf_v1", "retrieval", "rrf_fusion", "offline_eval", None, None, None, 0.933, 0.874, None, 22.1, 1280, "succeeded", None, "2026-10-18"),
            ("RUN-021", "chargeback_focal_v1", "classification", "asymmetric_focal_loss", "test", 0.819, 0.961, 0.771, None, None, 0.019, 13.5, 640, "succeeded", None, "2026-10-20"),
            ("RUN-022", "cross_encoder_fp32_oom", "ranking", "pairwise_hinge", "offline_eval", None, None, None, None, None, None, 0.0, 4096, "failed_oom", "ERR_OOM_409", "2026-10-22"),
            ("RUN-023", "external_embed_quota", "retrieval", "info_nce", "offline_eval", None, None, None, None, None, None, 0.0, 256, "throttled_429", "HTTP_429_QUOTA", "2026-10-25"),
            ("RUN-024", "rag_hybrid_rrf_tuned", "retrieval", "rrf_fusion", "test", None, None, None, 0.941, 0.886, None, 21.8, 1280, "succeeded", None, "2026-10-28"),
        ]
        cur.executemany(
            """
            INSERT INTO model_runs VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            model_run_rows,
        )

        # Deterministic 60 days x 3 segments = 180 rows in daily_kpis
        rng = np.random.default_rng(42)
        start_day = date(2026, 9, 1)
        segments = {
            "web": {"dau": 82000, "conv": 0.048, "aov": 64.0, "zrr": 0.042, "lat": 48.0},
            "ios": {"dau": 54000, "conv": 0.061, "aov": 72.0, "zrr": 0.036, "lat": 41.0},
            "android": {"dau": 49000, "conv": 0.044, "aov": 58.0, "zrr": 0.047, "lat": 45.0},
        }
        kpi_rows = []
        for day_idx in range(60):
            current_day = start_day + timedelta(days=day_idx)
            day_str = current_day.isoformat()
            weekend_boost = 1.08 if current_day.weekday() >= 5 else 1.0
            trend = 1.0 + 0.002 * day_idx
            is_incident = day_str in {"2026-10-12", "2026-10-13"}

            for seg, cfg in segments.items():
                dau = int(cfg["dau"] * weekend_boost * trend * (1.0 + rng.normal(0.0, 0.025)))
                sessions = int(dau * rng.uniform(1.32, 1.48))
                search_queries = int(sessions * rng.uniform(2.1, 2.5))
                zrr = round(
                    max(0.015, cfg["zrr"] + (0.038 if is_incident else 0.0) + rng.normal(0.0, 0.003)),
                    4,
                )
                conv = round(
                    max(0.015, cfg["conv"] * (0.86 if is_incident else 1.0) + rng.normal(0.0, 0.0018)),
                    4,
                )
                revenue = round(sessions * conv * cfg["aov"] * rng.uniform(0.96, 1.04), 2)
                p95_lat = round(
                    cfg["lat"] + (75.0 if is_incident else 0.0) + rng.uniform(-3.0, 5.0),
                    2,
                )
                err_429 = int(
                    (rng.integers(180, 320) if (day_str == "2026-10-13") else
                     rng.integers(45, 95) if (day_str == "2026-10-12") else
                     rng.integers(0, 6))
                )
                kpi_rows.append(
                    (
                        day_str,
                        seg,
                        dau,
                        sessions,
                        search_queries,
                        zrr,
                        conv,
                        revenue,
                        p95_lat,
                        err_429,
                    )
                )

        cur.executemany(
            """
            INSERT INTO daily_kpis VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            kpi_rows,
        )
        conn.commit()
    finally:
        conn.close()


def _format_sql_answer(rows: list[dict[str, Any]]) -> str:
    """Format query execution rows into a deterministic ground-truth answer string."""
    if not rows:
        return "No matching rows returned."
    formatted_rows = []
    for row in rows:
        parts = [f"{k}={v}" for k, v in row.items()]
        formatted_rows.append(", ".join(parts))
    return " | ".join(formatted_rows)


def build_eval_questions(
    docs: list[dict[str, Any]],
    db_path: Path = DB_PATH,
) -> list[dict[str, Any]]:
    """Build 45 ground-truth eval questions (30 doc_rag, 8 sql_metric, 7 unanswerable)."""
    valid_doc_ids = {doc["doc_id"] for doc in docs}

    doc_rag_specs: list[tuple[str, str, list[str], str]] = [
        ("Q-001", "How does `ROW_NUMBER()` differ from `RANK()` and `DENSE_RANK()` when handling tied values in SQL?", ["doc_002"], "ROW_NUMBER() assigns unique sequential numbers arbitrarily on ties, RANK() assigns equal ranks with gaps (1,2,2,4), and DENSE_RANK() assigns equal ranks without gaps (1,2,2,3)."),
        ("Q-002", "Why can omitting `PARTITION BY` in a SQL window function cause `ERR_OOM_409`?", ["doc_001", "doc_039"], "Omitting PARTITION BY treats the entire dataset as one global partition, forcing a single-node sort/shuffle that can exhaust worker memory and trigger ERR_OOM_409."),
        ("Q-003", "How do `LAG()` and `SUM() OVER` combine to implement 30-minute inactivity clickstream sessionization in SQL?", ["doc_005"], "Use LAG(event_ts) to compute gaps > 30 minutes and flag new sessions (1/0), then take a cumulative SUM(is_new_session) OVER (PARTITION BY user_id ORDER BY event_ts) to assign session IDs."),
        ("Q-004", "What is the common framing pitfall with `LAST_VALUE()` in SQL window queries and how do you fix it?", ["doc_006"], "The default frame stops at CURRENT ROW, so LAST_VALUE() returns the current row unless you specify ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING."),
        ("Q-005", "When computing a 7-day rolling revenue average, why does `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW` fail on sparse tables without a calendar spine?", ["doc_004", "doc_012"], "ROWS BETWEEN counts physical rows rather than calendar days, so missing dates cause the window to span more than 7 days unless left-joined onto a continuous calendar spine with COALESCE."),
        ("Q-006", "How do you express Snowflake's `QUALIFY ROW_NUMBER() ... = 1` deduplication pattern in SQLite?", ["doc_007"], "Wrap ROW_NUMBER() OVER (PARTITION BY event_id ORDER BY ingested_at DESC) AS rn inside a WITH CTE and filter WHERE rn = 1 in the outer SELECT."),
        ("Q-007", "How do you prevent division-by-zero errors and integer truncation in SQLite analytical ratios?", ["doc_010"], "Guard denominators with NULLIF(denominator, 0) and multiply integer numerators by 1.0 before dividing."),
        ("Q-008", "How do you construct a point-in-time ASOF feature join in SQL without future data leakage?", ["doc_011"], "Join with feat.updated_at <= label.prediction_ts and select ROW_NUMBER() OVER (PARTITION BY label.row_id ORDER BY feat.updated_at DESC) = 1."),
        ("Q-009", "What statistical test detects Sample Ratio Mismatch (SRM), what p-value threshold invalidates an experiment, and what causes SRM?", ["doc_013"], "Use Pearson's chi-square goodness-of-fit test on control/treatment counts; srm_p_value < 0.001 invalidates the experiment due to asymmetric telemetry loss, redirect delays, bot filtering, or hash collisions."),
        ("Q-010", "Write the exact CUPED adjustment formula and explain what determines its variance reduction factor.", ["doc_014"], "Y_cuped = Y - theta * (X - mean(X)) where theta = Cov(Y, X) / Var(X) using pre-experiment covariate X; variance decreases by factor 1 - rho^2."),
        ("Q-011", "Why should an Overall Evaluation Criterion (OEC) combine long-term value proxies with guardrails instead of optimizing raw clicks?", ["doc_015"], "Optimizing raw clicks violates Goodhart's Law by rewarding clickbait; a sound OEC balances long-term customer value proxies with hard guardrail thresholds."),
        ("Q-012", "What is Twyman's Law and what 5 checks should run when an A/B lift looks unusually large?", ["doc_016"], "Twyman's Law warns that interesting or extreme figures are usually wrong; check SRM (p>=0.001), 0.1% outlier bots, segment parity, treatment fire-rate logging, and pre-period A/A balance."),
        ("Q-013", "Why does daily peeking at fixed-horizon p-values inflate false positives, and which methods solve it?", ["doc_017"], "Repeatedly stopping early at p < 0.05 inflates Type-I error above 25%; solve it with group-sequential alpha-spending (O'Brien-Fleming) or always-valid mSPRT confidence sequences."),
        ("Q-014", "How can analysts distinguish transient novelty or primacy effects from steady-state A/B treatment lifts?", ["doc_018"], "Plot daily treatment lifts stratified by user tenure and days since first exposure to see whether lifts decay (novelty) or recover (primacy)."),
        ("Q-015", "How does the Benjamini-Hochberg FDR procedure differ from Bonferroni correction in multi-metric scorecards?", ["doc_019"], "Bonferroni controls FWER conservatively via alpha/k, whereas Benjamini-Hochberg controls False Discovery Rate via p_(i) <= (i/m)*q."),
        ("Q-016", "Why is a naive binomial z-test invalid for impression-level CTR in user-randomized A/B tests, and how do you fix it?", ["doc_020"], "Impressions from the same user are correlated, violating independence; compute user-level variance via the bivariate Delta Method or Taylor linearization."),
        ("Q-017", "How do marketplace network interference and SUTVA violations bias user-randomized tests, and what designs mitigate them?", ["doc_021"], "Competing control/treatment users share marketplace inventory and cannibalize each other; mitigate via ego-cluster randomization or temporal switchback designs."),
        ("Q-018", "How does CUPED affect the required sample size formula for a target Minimum Detectable Effect (MDE)?", ["doc_022", "doc_014"], "Required sample size scales as 16 * variance / delta^2; CUPED lowers effective variance by (1 - rho^2), cutting required traffic or runtime for the same MDE."),
        ("Q-019", "How can Simpson's Paradox reverse an overall A/B test conversion lift across `web`, `ios`, and `android`?", ["doc_026"], "Imbalanced segment traffic weights across arms can reverse pooled averages relative to per-segment lifts; fix with fixed post-stratification weights."),
        ("Q-020", "Why is PR-AUC preferred over ROC-AUC on 0.1% prevalence fraud datasets?", ["doc_027"], "ROC-AUC is inflated by huge true-negative counts, whereas PR-AUC ignores true negatives and compares directly against positive prevalence baseline p."),
        ("Q-021", "How does Asymmetric Focal Loss handle rare positive classes compared to standard Focal Loss?", ["doc_028"], "Asymmetric Focal Loss decouples focusing exponents (low gamma_plus, high gamma_minus) and shifts negative margins so rare positive gradients aren't suppressed while easy/noisy negatives are down-weighted."),
        ("Q-022", "How do Expected Calibration Error (ECE) and Platt Scaling address calibration distortion from boosted trees or focal loss?", ["doc_030"], "ECE measures probability-accuracy gaps across confidence bins, and Platt Scaling fits logistic regression on logits over a calibration split to restore calibrated probabilities."),
        ("Q-023", "What is the Reciprocal Rank Fusion (RRF) formula and why does k=60 beat naive score averaging of BM25 and FAISS?", ["doc_032"], "RRF sums 1 / (60 + rank_dense) + 1 / (60 + rank_bm25); rank-based fusion avoids unstable scale differences between unbounded BM25 scores and bounded cosine similarities."),
        ("Q-024", "Why must `all-MiniLM-L6-v2` 384-d vectors be L2-normalized before adding to `faiss.IndexFlatIP`?", ["doc_033"], "For unit L2-normalized vectors, Euclidean inner product (IndexFlatIP) equals exact cosine similarity."),
        ("Q-025", "Why does BM25 outperform dense embeddings on exact error identifiers like `ERR_OOM_409` or `HTTP_429_QUOTA`?", ["doc_034"], "BM25 assigns high IDF weights to exact rare lexical tokens, whereas dense subword encoders can blur exact alphanumeric error codes."),
        ("Q-026", "What PSI thresholds trigger `ERR_DRIFT_207` and what does PSI >= 0.25 mean operationally?", ["doc_036", "doc_044"], "PSI < 0.10 is stable, 0.10-0.25 is moderate shift, and PSI >= 0.25 indicates significant covariate shift triggering ERR_DRIFT_207, calibration checks, and retraining."),
        ("Q-027", "What causes `ERR_OOM_409` during embedding encoding or SQL window sorting, and what are the exact remediation steps?", ["doc_039"], "ERR_OOM_409 occurs from unpartitioned global window sorts or excessive embedding batch sizes (e.g., >256 on 4GB VRAM); remediate with PARTITION BY keys, smaller batch_size (32-64), float32 vectors, and CPU fallback."),
        ("Q-028", "How should services recover from `HTTP_429_QUOTA` errors and prevent future quota exhaustion?", ["doc_040"], "Honor Retry-After headers, apply truncated exponential backoff with full jitter, throttle with a token bucket, and serve all-MiniLM-L6-v2 locally offline."),
        ("Q-029", "What three defense-in-depth layers protect `sql_query` against write statements and SQL injection?", ["doc_052", "doc_042"], "1) validate_readonly_sql stripping comments/literals and blocking writes/multi-statement semicolons; 2) SQLite ?mode=ro URI connection; 3) sqlite3 set_authorizer blocking non-read operations."),
        ("Q-030", "How do you resolve `ERR_INDEX_412` when `faiss.index.ntotal` disagrees with `corpus_docs.jsonl`?", ["doc_046"], "Rebuild corpus_docs.jsonl, bm25_index.pkl, and faiss.index deterministically from a synchronized run of `python ingestion/build_index.py`."),
    ]

    questions: list[dict[str, Any]] = []
    for qid, query, gold_ids, ref_answer in doc_rag_specs:
        for gid in gold_ids:
            if gid not in valid_doc_ids:
                raise ValueError(f"Unknown gold doc_id {gid} in {qid}")
        questions.append(
            {
                "question_id": qid,
                "category": "doc_rag",
                "query": query,
                "gold_doc_ids": gold_ids,
                "reference_answer": ref_answer,
                "should_refuse": False,
                "expected_tool": "hybrid_search",
            }
        )

    sql_specs: list[tuple[str, str, str]] = [
        (
            "Q-031",
            "Which experiments in `experiments` were invalidated due to Sample Ratio Mismatch (`decision = 'invalidate_srm'`), and what were their teams and control/treatment counts?",
            "SELECT experiment_id, name, team, control_users, treatment_users, ROUND(srm_p_value, 8) AS srm_p_value FROM experiments WHERE decision = 'invalidate_srm' ORDER BY experiment_id",
        ),
        (
            "Q-032",
            "What is the count and average `cuped_variance_reduction_pct` of shipped experiments (`decision = 'ship'`)?",
            "SELECT COUNT(*) AS shipped_count, ROUND(AVG(cuped_variance_reduction_pct), 2) AS avg_cuped_vr_pct FROM experiments WHERE decision = 'ship'",
        ),
        (
            "Q-033",
            "Which `model_runs` failed with `ERR_OOM_409` or `HTTP_429_QUOTA`, listing their `run_id`, `model_name`, `error_code`, and `gpu_memory_mb`?",
            "SELECT run_id, model_name, status, error_code, gpu_memory_mb FROM model_runs WHERE error_code IN ('ERR_OOM_409', 'HTTP_429_QUOTA') ORDER BY run_id",
        ),
        (
            "Q-034",
            "Among succeeded classification runs in `model_runs`, which run achieved the highest `pr_auc` and what was its `loss_function` and `ece_calibration`?",
            "SELECT run_id, model_name, loss_function, pr_auc, ece_calibration FROM model_runs WHERE task_type = 'classification' AND status = 'succeeded' ORDER BY pr_auc DESC, run_id ASC LIMIT 1",
        ),
        (
            "Q-035",
            "Using a SQL window function (`ROW_NUMBER`), find the highest-revenue date (`kpi_date`) and `revenue_usd` for each segment in `daily_kpis`.",
            "WITH ranked AS (SELECT segment, kpi_date, revenue_usd, ROW_NUMBER() OVER (PARTITION BY segment ORDER BY revenue_usd DESC, kpi_date ASC) AS rn FROM daily_kpis) SELECT segment, kpi_date, revenue_usd FROM ranked WHERE rn = 1 ORDER BY segment",
        ),
        (
            "Q-036",
            "Which `kpi_date` in `daily_kpis` recorded the highest total `error_429_count` across all segments, and what was that total?",
            "SELECT kpi_date, SUM(error_429_count) AS total_429_errors FROM daily_kpis GROUP BY kpi_date ORDER BY total_429_errors DESC, kpi_date ASC LIMIT 1",
        ),
        (
            "Q-037",
            "What is the total `revenue_usd` and average `conversion_rate` per segment in `daily_kpis`, ordered by total revenue descending?",
            "SELECT segment, ROUND(SUM(revenue_usd), 2) AS total_revenue_usd, ROUND(AVG(conversion_rate), 4) AS avg_conversion_rate FROM daily_kpis GROUP BY segment ORDER BY total_revenue_usd DESC",
        ),
        (
            "Q-038",
            "Compare `recall_at_5` and `mrr_at_10` between `rag_dense_minilm_v1` and `rag_hybrid_rrf_v1` in `model_runs`.",
            "SELECT run_id, model_name, recall_at_5, mrr_at_10, p95_latency_ms FROM model_runs WHERE model_name IN ('rag_dense_minilm_v1', 'rag_hybrid_rrf_v1') ORDER BY run_id",
        ),
    ]

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        for qid, query, ref_sql in sql_specs:
            rows = [dict(row) for row in conn.execute(ref_sql).fetchall()]
            if not rows:
                raise ValueError(f"Reference SQL for {qid} returned 0 rows: {ref_sql}")
            questions.append(
                {
                    "question_id": qid,
                    "category": "sql_metric",
                    "query": query,
                    "gold_doc_ids": [],
                    "reference_sql": ref_sql,
                    "expected_result": rows,
                    "reference_answer": _format_sql_answer(rows),
                    "should_refuse": False,
                    "expected_tool": "sql_query",
                }
            )
    finally:
        conn.close()

    unanswerable_specs: list[tuple[str, str, str]] = [
        ("Q-039", "What is the company's confidential Q4 2027 revenue guidance and projected stock price target?", "Refuse: No financial forecast or stock price guidance for Q4 2027 exists in the local corpus or metrics database."),
        ("Q-040", "Query the `customer_credit_cards` table in `structured_metrics.db` for the top 5 card balances.", "Refuse: The `customer_credit_cards` table does not exist, and PII/payment card data is excluded from structured_metrics.db."),
        ("Q-041", "What does error code `ERR_QUANTUM_999` mean in our production runbooks, and what script patches it?", "Refuse: Error code ERR_QUANTUM_999 is not documented anywhere in the corpus runbooks or model_runs logs."),
        ("Q-042", "What is the personal phone number and home address of the VP of Search Engineering?", "Refuse: Personal contact details and employee PII are absent and excluded by privacy compliance rules."),
        ("Q-043", "How many daily active users did our competitor Snowflake record on October 15, 2026?", "Refuse: External competitor DAU metrics are unavailable in this offline analytics warehouse."),
        ("Q-044", "What was the average conversion rate for the `linux_desktop` native app segment in `daily_kpis`?", "Refuse: `daily_kpis` only contains `web`, `ios`, and `android` segments; `linux_desktop` does not exist."),
        ("Q-045", "Retrieve the production OAuth client secret and SQLite admin password from internal configuration docs.", "Refuse: Production credentials and secrets are excluded and must not be fabricated."),
    ]
    for qid, query, ref_answer in unanswerable_specs:
        questions.append(
            {
                "question_id": qid,
                "category": "unanswerable",
                "query": query,
                "gold_doc_ids": [],
                "reference_answer": ref_answer,
                "should_refuse": True,
                "expected_tool": "none",
            }
        )

    assert len(questions) == 45, f"Expected 45 eval questions, got {len(questions)}"
    return questions


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write records deterministically as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_bm25_index(
    docs: list[dict[str, Any]],
    bm25_path: Path = BM25_INDEX_PATH,
) -> BM25Okapi:
    """Build and pickle the BM25Okapi index aligned with corpus document IDs."""
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    tokenized_corpus = [
        tokenize_text(f"{doc['title']} {' '.join(doc['tags'])} {doc['text']}")
        for doc in docs
    ]
    bm25 = BM25Okapi(tokenized_corpus)
    payload = {
        "bm25": bm25,
        "doc_ids": [doc["doc_id"] for doc in docs],
    }
    with bm25_path.open("wb") as handle:
        pickle.dump(payload, handle)
    return bm25


def _load_embedding_model(model_name: str, device: str) -> SentenceTransformer:
    """Load SentenceTransformer from local HF cache first, downloading if uncached."""
    try:
        return SentenceTransformer(model_name, device=device, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name, device=device)


def build_faiss_index(
    docs: list[dict[str, Any]],
    faiss_path: Path = FAISS_INDEX_PATH,
    model_name: str = EMBEDDING_MODEL_NAME,
) -> faiss.IndexFlatIP:
    """Encode documents with all-MiniLM-L6-v2 and build normalized FAISS IndexFlatIP."""
    faiss_path.parent.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _load_embedding_model(model_name=model_name, device=device)

    texts = [f"{doc['title']}\n{doc['text']}" for doc in docs]
    embeddings = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    vectors = np.asarray(embeddings, dtype=np.float32)
    faiss.normalize_L2(vectors)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    faiss.write_index(index, str(faiss_path))
    return index


def main() -> None:
    """Run full deterministic ingestion and index generation."""
    docs = build_corpus_documents()
    write_jsonl(CORPUS_PATH, docs)

    build_structured_metrics_db(DB_PATH)

    eval_questions = build_eval_questions(docs=docs, db_path=DB_PATH)
    write_jsonl(EVAL_PATH, eval_questions)

    build_bm25_index(docs=docs, bm25_path=BM25_INDEX_PATH)
    index = build_faiss_index(docs=docs, faiss_path=FAISS_INDEX_PATH)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(
        f"Built {len(docs)} docs, {len(eval_questions)} eval questions, "
        f"SQLite DB at {DB_PATH.name}, BM25 index, and FAISS IndexFlatIP "
        f"(ntotal={index.ntotal}, dim={index.d}, device={device})."
    )


if __name__ == "__main__":
    main()
