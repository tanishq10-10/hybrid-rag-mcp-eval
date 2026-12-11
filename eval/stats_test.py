"""Paired bootstrap and two-sided Wilcoxon statistical evaluation for Variant A vs B."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PER_QUERY_METRICS_PATH = ARTIFACTS_DIR / "per_query_metrics.csv"
TOOL_FAILURES_PATH = ARTIFACTS_DIR / "tool_failures.csv"
AB_EVAL_SUMMARY_PATH = ARTIFACTS_DIR / "ab_eval_summary.csv"
AB_COMPARISON_PNG_PATH = ARTIFACTS_DIR / "ab_comparison.png"

DEFAULT_N_RESAMPLES = 1000
DEFAULT_SEED = 42


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = DEFAULT_N_RESAMPLES,
    ci: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Compute paired mean lift (Variant B - Variant A) and percentile bootstrap CI."""
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1 or len(arr_a) != len(arr_b):
        raise ValueError("scores_a and scores_b must be 1D sequences of equal length.")
    if len(arr_a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty.")
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1.")
    if not (0.0 < ci < 1.0):
        raise ValueError("ci must lie strictly between 0 and 1.")

    diffs = arr_b - arr_a
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_lifts = diffs[indices].mean(axis=1)

    alpha = 1.0 - ci
    ci_low = float(np.percentile(boot_lifts, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_lifts, 100.0 * (1.0 - alpha / 2.0)))

    return {
        "n": float(len(diffs)),
        "mean_a": float(np.mean(arr_a)),
        "mean_b": float(np.mean(arr_b)),
        "mean_lift": float(np.mean(diffs)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_resamples": float(n_resamples),
    }


def paired_wilcoxon_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> tuple[float, float]:
    """Run two-sided Wilcoxon signed-rank test on paired samples (Variant B vs A)."""
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1 or len(arr_a) != len(arr_b):
        raise ValueError("scores_a and scores_b must be 1D sequences of equal length.")
    if len(arr_a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty.")

    diffs = arr_b - arr_a
    if np.allclose(diffs, 0.0):
        return 0.0, 1.0

    result = wilcoxon(arr_b, arr_a, zero_method="wilcox", alternative="two-sided")
    stat = float(result.statistic)
    p_val = float(result.pvalue)
    if np.isnan(p_val):
        p_val = 1.0
    return stat, p_val


def evaluate_paired_metric(
    scope: str,
    metric: str,
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute bootstrap CI and two-sided Wilcoxon test for a single paired metric."""
    boot = paired_bootstrap_ci(
        scores_a=scores_a,
        scores_b=scores_b,
        n_resamples=n_resamples,
        ci=0.95,
        seed=seed,
    )
    stat, p_val = paired_wilcoxon_test(scores_a=scores_a, scores_b=scores_b)
    return {
        "scope": scope,
        "metric": metric,
        "n_pairs": int(boot["n"]),
        "mean_variant_a": round(boot["mean_a"], 6),
        "mean_variant_b": round(boot["mean_b"], 6),
        "mean_lift": round(boot["mean_lift"], 6),
        "ci_95_low": round(boot["ci_low"], 6),
        "ci_95_high": round(boot["ci_high"], 6),
        "wilcoxon_stat": round(stat, 6),
        "wilcoxon_p_value": round(p_val, 6),
        "significant_at_0_05": bool(p_val < 0.05),
        "n_resamples": int(n_resamples),
    }


def _extract_paired_vectors(
    df: pd.DataFrame,
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Align Variant A and Variant B values by question_id for strict pairing."""
    sub_a = df[df["variant"] == "A_dense"][["question_id", metric]].dropna()
    sub_b = df[df["variant"] == "B_hybrid_rrf"][["question_id", metric]].dropna()
    merged = pd.merge(sub_a, sub_b, on="question_id", suffixes=("_a", "_b")).sort_values(
        "question_id"
    )
    return (
        merged[f"{metric}_a"].to_numpy(dtype=np.float64),
        merged[f"{metric}_b"].to_numpy(dtype=np.float64),
    )


def compute_ab_summary(
    metrics_df: pd.DataFrame,
    failures_df: pd.DataFrame | None = None,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Compute full paired statistical summary table from per_query_metrics.csv."""
    summary_rows: list[dict[str, Any]] = []

    ret_df = metrics_df[metrics_df["stage"] == "retrieval_ab"]
    if not ret_df.empty:
        doc_ret = ret_df[ret_df["category"] == "doc_rag"]
        for metric in ("recall_at_5", "mrr_at_5", "ndcg_at_5"):
            vec_a, vec_b = _extract_paired_vectors(doc_ret, metric)
            if len(vec_a) > 0:
                summary_rows.append(
                    evaluate_paired_metric(
                        scope="stage1_retrieval_doc_rag",
                        metric=metric,
                        scores_a=vec_a,
                        scores_b=vec_b,
                        n_resamples=n_resamples,
                        seed=seed,
                    )
                )

        lat_a, lat_b = _extract_paired_vectors(ret_df, "retrieval_latency_ms")
        if len(lat_a) > 0:
            summary_rows.append(
                evaluate_paired_metric(
                    scope="stage1_retrieval_all",
                    metric="retrieval_latency_ms",
                    scores_a=lat_a,
                    scores_b=lat_b,
                    n_resamples=n_resamples,
                    seed=seed,
                )
            )

    e2e_df = metrics_df[metrics_df["stage"] == "agent_e2e"]
    if not e2e_df.empty:
        paired_e2e = e2e_df[e2e_df["paired_gen_subset"].astype(bool)]
        for metric in ("faithfulness", "reference_overlap", "agent_latency_ms"):
            vec_a, vec_b = _extract_paired_vectors(paired_e2e, metric)
            if len(vec_a) > 0:
                summary_rows.append(
                    evaluate_paired_metric(
                        scope="stage2_agent_paired_15q",
                        metric=metric,
                        scores_a=vec_a,
                        scores_b=vec_b,
                        n_resamples=n_resamples,
                        seed=seed,
                    )
                )

        # Stage 2 Variant B full 45-query audit summary rows
        b_full = e2e_df[e2e_df["variant"] == "B_hybrid_rrf"]
        if not b_full.empty:
            b_traps = b_full[b_full["should_refuse"].astype(bool)]
            b_ans = b_full[~b_full["should_refuse"].astype(bool)]
            refusal_rate = float(b_traps["refused"].astype(bool).mean()) if not b_traps.empty else np.nan
            faith_ans = float(b_ans["faithfulness"].mean()) if not b_ans.empty else np.nan
            p95_lat = float(np.percentile(b_full["agent_latency_ms"].dropna(), 95))
            if failures_df is not None and not failures_df.empty and "variant" in failures_df.columns:
                total_failures = int((failures_df["variant"] == "B_hybrid_rrf").sum())
            elif failures_df is not None:
                total_failures = int(len(failures_df))
            else:
                total_failures = int(b_full["tool_failure_count"].sum())

            for audit_metric, val, n_obs in (
                ("unanswerable_refusal_rate", refusal_rate, len(b_traps)),
                ("answerable_faithfulness", faith_ans, len(b_ans)),
                ("p95_agent_latency_ms", p95_lat, len(b_full)),
                ("total_tool_failures", float(total_failures), len(b_full)),
            ):
                summary_rows.append(
                    {
                        "scope": "stage2_variant_b_audit",
                        "metric": audit_metric,
                        "n_pairs": int(n_obs),
                        "mean_variant_a": np.nan,
                        "mean_variant_b": round(float(val), 6) if not np.isnan(val) else np.nan,
                        "mean_lift": np.nan,
                        "ci_95_low": np.nan,
                        "ci_95_high": np.nan,
                        "wilcoxon_stat": np.nan,
                        "wilcoxon_p_value": np.nan,
                        "significant_at_0_05": np.nan,
                        "n_resamples": 0,
                    }
                )

    return pd.DataFrame(summary_rows)


def plot_ab_comparison(
    summary_df: pd.DataFrame,
    output_path: Path = AB_COMPARISON_PNG_PATH,
) -> None:
    """Render Variant A vs Variant B comparison chart with 95% bootstrap CIs."""
    quality_metrics = ("recall_at_5", "mrr_at_5", "ndcg_at_5", "faithfulness", "reference_overlap")
    plot_df = summary_df[summary_df["metric"].isin(quality_metrics)].copy()
    if plot_df.empty:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [
        f"{row['metric']}\n(n={int(row['n_pairs'])})"
        for _, row in plot_df.iterrows()
    ]
    x = np.arange(len(plot_df))
    width = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)

    # Panel 1: Grouped bars for Variant A vs Variant B
    bars_a = ax1.bar(
        x - width / 2,
        plot_df["mean_variant_a"],
        width,
        label="Variant A (Dense Control)",
        color="#4C78A8",
    )
    bars_b = ax1.bar(
        x + width / 2,
        plot_df["mean_variant_b"],
        width,
        label="Variant B (Hybrid RRF Treatment)",
        color="#F58518",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("Mean Score")
    ax1.set_title("Variant A (Dense) vs Variant B (Hybrid RRF)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8)

    for bar in list(bars_a) + list(bars_b):
        h = bar.get_height()
        ax1.annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    # Panel 2: Paired Bootstrap Mean Lift + 95% CI + Wilcoxon p-value
    lifts = plot_df["mean_lift"].to_numpy(dtype=np.float64)
    err_low = np.maximum(0.0, lifts - plot_df["ci_95_low"].to_numpy(dtype=np.float64))
    err_high = np.maximum(0.0, plot_df["ci_95_high"].to_numpy(dtype=np.float64) - lifts)

    ax2.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    ax2.errorbar(
        x,
        lifts,
        yerr=[err_low, err_high],
        fmt="o",
        color="#2CA02C",
        ecolor="#2CA02C",
        elinewidth=2.0,
        capsize=5,
        markersize=7,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Paired Mean Lift (Variant B - Variant A)")
    ax2.set_title("1,000-Resample Bootstrap 95% CI & Wilcoxon p-value")
    ax2.margins(y=0.22)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    for idx, (_, row) in enumerate(plot_df.iterrows()):
        y_top = float(row["ci_95_high"])
        ax2.annotate(
            f"Δ={row['mean_lift']:+.3f}\np={row['wilcoxon_p_value']:.3g}",
            xy=(idx, y_top),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Load per-query metrics, run paired statistical tests, and save summary + chart."""
    if not PER_QUERY_METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {PER_QUERY_METRICS_PATH}. Run `python eval/run_ab_eval.py` first."
        )

    metrics_df = pd.read_csv(PER_QUERY_METRICS_PATH)
    failures_df = pd.read_csv(TOOL_FAILURES_PATH) if TOOL_FAILURES_PATH.exists() else None

    summary_df = compute_ab_summary(metrics_df=metrics_df, failures_df=failures_df)
    AB_EVAL_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(AB_EVAL_SUMMARY_PATH, index=False)

    plot_ab_comparison(summary_df=summary_df, output_path=AB_COMPARISON_PNG_PATH)

    print("=== Paired A/B Statistical Summary (1,000-Resample Bootstrap & Wilcoxon) ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved {AB_EVAL_SUMMARY_PATH} and {AB_COMPARISON_PNG_PATH}.")


if __name__ == "__main__":
    main()
