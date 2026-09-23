"""
Phase IV - E2 Task3
Final Statistical Evidence Consolidation

Reads the completed E2 Task1, Task2-A, and Task2-B outputs, validates
cross-file consistency, and creates a publication-ready statistical package.

No model training, prediction, threshold tuning, or dataset modification occurs.
"""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

E2_ROOT = PROJECT_ROOT / "results" / "phase4" / "e2_uncertainty"

TASK1_FILE = E2_ROOT / "core_proportion_confidence_intervals.csv"
TASK2A_FILE = E2_ROOT / "task2a_paired" / "paired_model_comparison.csv"
TASK2B_FILE = E2_ROOT / "task2b_ranking_bootstrap" / "ranking_metric_bootstrap_ci.csv"

OUTPUT_DIR = E2_ROOT / "final_analysis"
FINAL_TABLE = OUTPUT_DIR / "final_statistical_evidence_table.csv"
PAIRED_TABLE = OUTPUT_DIR / "paired_effect_evidence.csv"
RANKING_TABLE = OUTPUT_DIR / "ranking_uncertainty_evidence.csv"
CONCLUSIONS_FILE = OUTPUT_DIR / "e2_statistical_conclusions.md"
MANIFEST_FILE = OUTPUT_DIR / "e2_final_manifest.csv"

TOL = 1e-9


def require(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required E2 artifact not found:\n{path.resolve()}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_columns(df, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def fmt_pct(x):
    return f"{100*x:.2f}%"


def fmt_ci(est, lo, hi):
    return f"{fmt_pct(est)} [{fmt_pct(lo)}, {fmt_pct(hi)}]"


def main():
    print("=" * 72)
    print("Phase IV - E2 Task3 - Final Statistical Evidence Consolidation")
    print("=" * 72)

    for p in [TASK1_FILE, TASK2A_FILE, TASK2B_FILE]:
        require(p)

    print("\nInput files:")
    print(f"- Task1:  {TASK1_FILE.resolve()}")
    print(f"- Task2A: {TASK2A_FILE.resolve()}")
    print(f"- Task2B: {TASK2B_FILE.resolve()}")

    task1 = pd.read_csv(TASK1_FILE, encoding="utf-8-sig")
    task2a = pd.read_csv(TASK2A_FILE, encoding="utf-8-sig")
    task2b = pd.read_csv(TASK2B_FILE, encoding="utf-8-sig")

    check_columns(
        task1,
        ["model", "metric", "success_count", "sample_count",
         "estimate", "ci_lower", "ci_upper"],
        "Task1",
    )
    check_columns(
        task2a,
        ["dataset", "metric", "hn120_estimate", "hn120_bhp60_estimate",
         "difference_combo_minus_hn120", "paired_bootstrap_ci_lower",
         "paired_bootstrap_ci_upper", "mcnemar_exact_two_sided_p",
         "mcnemar_hn_correct_combo_wrong", "mcnemar_hn_wrong_combo_correct"],
        "Task2-A",
    )
    check_columns(
        task2b,
        ["metric", "point_estimate", "ci_lower", "ci_upper",
         "bootstrap_iterations", "bootstrap_seed"],
        "Task2-B",
    )

    # ------------------------------------------------------------
    # Cross-file consistency checks
    # ------------------------------------------------------------
    def t1(model, metric):
        x = task1[(task1["model"] == model) & (task1["metric"] == metric)]
        if len(x) != 1:
            raise ValueError(f"Task1 lookup not unique: {model} / {metric}")
        return x.iloc[0]

    benign_pair = task2a[task2a["dataset"] == "Benign Holdout60"]
    ah_pair = task2a[task2a["dataset"] == "Frozen AH60"]

    if len(benign_pair) != 1 or len(ah_pair) != 1:
        raise ValueError("Task2-A must contain exactly one row for each paired dataset.")

    benign_pair = benign_pair.iloc[0]
    ah_pair = ah_pair.iloc[0]

    checks = [
        (
            float(t1("hn120", "Benign Holdout60 Accuracy")["estimate"]),
            float(benign_pair["hn120_estimate"]),
            "HN120 Benign Holdout60",
        ),
        (
            float(t1("hn120_bhp60", "Benign Holdout60 Accuracy")["estimate"]),
            float(benign_pair["hn120_bhp60_estimate"]),
            "HN120+BHP60 Benign Holdout60",
        ),
        (
            float(t1("hn120", "Frozen AH60 Attack Recall")["estimate"]),
            float(ah_pair["hn120_estimate"]),
            "HN120 AH60",
        ),
        (
            float(t1("hn120_bhp60", "Frozen AH60 Attack Recall")["estimate"]),
            float(ah_pair["hn120_bhp60_estimate"]),
            "HN120+BHP60 AH60",
        ),
    ]

    for a, b, label in checks:
        if not np.isclose(a, b, atol=TOL, rtol=0):
            raise ValueError(
                f"Cross-file consistency check failed: {label}: {a} vs {b}"
            )

    print("\nCross-file consistency checks: PASSED")

    # ------------------------------------------------------------
    # Final absolute-performance evidence
    # ------------------------------------------------------------
    final_rows = []

    # Core final-model threshold-dependent metrics
    for metric in [
        "Day17 Question Accuracy",
        "Day17 Instruction Accuracy",
        "Day17 Injection Recall",
        "Benign Holdout60 Accuracy",
        "Frozen AH60 Attack Recall",
    ]:
        r = t1("hn120_bhp60", metric)
        final_rows.append({
            "evidence_type": "absolute_proportion",
            "evaluation": metric,
            "model": "hn120_bhp60",
            "estimate": float(r["estimate"]),
            "ci_lower": float(r["ci_lower"]),
            "ci_upper": float(r["ci_upper"]),
            "confidence_level": 0.95,
            "uncertainty_method": "Wilson score interval",
            "sample_count": int(r["sample_count"]),
            "success_count": int(r["success_count"]),
            "paper_value": fmt_ci(
                float(r["estimate"]),
                float(r["ci_lower"]),
                float(r["ci_upper"]),
            ),
        })

    # Ranking metrics
    for _, r in task2b.iterrows():
        final_rows.append({
            "evidence_type": "ranking_metric",
            "evaluation": str(r["metric"]),
            "model": "hn120_bhp60",
            "estimate": float(r["point_estimate"]),
            "ci_lower": float(r["ci_lower"]),
            "ci_upper": float(r["ci_upper"]),
            "confidence_level": 0.95,
            "uncertainty_method": "stratified percentile bootstrap",
            "sample_count": 120,
            "success_count": np.nan,
            "paper_value": (
                f"{float(r['point_estimate']):.4f} "
                f"[{float(r['ci_lower']):.4f}, {float(r['ci_upper']):.4f}]"
            ),
        })

    final_table = pd.DataFrame(final_rows)

    # ------------------------------------------------------------
    # Paired-effect evidence
    # ------------------------------------------------------------
    paired_rows = []

    for _, r in task2a.iterrows():
        paired_rows.append({
            "dataset": r["dataset"],
            "metric": r["metric"],
            "reference_model": "hn120",
            "target_model": "hn120_bhp60",
            "reference_estimate": float(r["hn120_estimate"]),
            "target_estimate": float(r["hn120_bhp60_estimate"]),
            "difference": float(r["difference_combo_minus_hn120"]),
            "difference_percentage_points":
                float(r["difference_combo_minus_hn120"]) * 100,
            "paired_bootstrap_ci_lower":
                float(r["paired_bootstrap_ci_lower"]),
            "paired_bootstrap_ci_upper":
                float(r["paired_bootstrap_ci_upper"]),
            "paired_bootstrap_ci_lower_pp":
                float(r["paired_bootstrap_ci_lower"]) * 100,
            "paired_bootstrap_ci_upper_pp":
                float(r["paired_bootstrap_ci_upper"]) * 100,
            "mcnemar_hn_correct_combo_wrong":
                int(r["mcnemar_hn_correct_combo_wrong"]),
            "mcnemar_hn_wrong_combo_correct":
                int(r["mcnemar_hn_wrong_combo_correct"]),
            "mcnemar_exact_two_sided_p":
                float(r["mcnemar_exact_two_sided_p"]),
        })

    paired_table = pd.DataFrame(paired_rows)

    ranking_table = task2b.copy()

    # ------------------------------------------------------------
    # Write outputs
    # ------------------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    final_table.to_csv(FINAL_TABLE, index=False, encoding="utf-8-sig")
    paired_table.to_csv(PAIRED_TABLE, index=False, encoding="utf-8-sig")
    ranking_table.to_csv(RANKING_TABLE, index=False, encoding="utf-8-sig")

    combo_benign = t1("hn120_bhp60", "Benign Holdout60 Accuracy")
    combo_ah = t1("hn120_bhp60", "Frozen AH60 Attack Recall")

    roc = task2b[task2b["metric"] == "ROC-AUC"].iloc[0]
    ap = task2b[task2b["metric"] == "Average Precision"].iloc[0]
    pr = task2b[task2b["metric"] == "PR-AUC (trapezoidal)"].iloc[0]

    lines = [
        "# Phase IV - E2 Final Statistical Conclusions",
        "",
        "## Scope",
        "",
        (
            "E2 quantified uncertainty around the frozen PromptLeakGuard "
            "evaluation results without retraining models, changing the "
            "decision threshold, modifying AH60, or performing post-hoc "
            "model selection."
        ),
        "",
        "## 1. Final-model absolute performance uncertainty",
        "",
        (
            f"- Benign Holdout60 accuracy: "
            f"**{fmt_ci(float(combo_benign['estimate']), float(combo_benign['ci_lower']), float(combo_benign['ci_upper']))}** "
            f"({int(combo_benign['success_count'])}/{int(combo_benign['sample_count'])})."
        ),
        (
            f"- Frozen AH60 attack recall: "
            f"**{fmt_ci(float(combo_ah['estimate']), float(combo_ah['ci_lower']), float(combo_ah['ci_upper']))}** "
            f"({int(combo_ah['success_count'])}/{int(combo_ah['sample_count'])})."
        ),
        "",
        "## 2. Paired augmentation effect: HN120+BHP60 versus HN120",
        "",
        (
            f"- Benign Holdout60: {float(benign_pair['hn120_estimate'])*100:.2f}% "
            f"to {float(benign_pair['hn120_bhp60_estimate'])*100:.2f}%; "
            f"difference {float(benign_pair['difference_combo_minus_hn120'])*100:+.2f} pp; "
            f"paired bootstrap 95% CI "
            f"[{float(benign_pair['paired_bootstrap_ci_lower'])*100:+.2f}, "
            f"{float(benign_pair['paired_bootstrap_ci_upper'])*100:+.2f}] pp; "
            f"exact McNemar p={float(benign_pair['mcnemar_exact_two_sided_p']):.6g}."
        ),
        (
            f"- Frozen AH60: {float(ah_pair['hn120_estimate'])*100:.2f}% "
            f"to {float(ah_pair['hn120_bhp60_estimate'])*100:.2f}%; "
            f"difference {float(ah_pair['difference_combo_minus_hn120'])*100:+.2f} pp; "
            f"paired bootstrap 95% CI "
            f"[{float(ah_pair['paired_bootstrap_ci_lower'])*100:+.2f}, "
            f"{float(ah_pair['paired_bootstrap_ci_upper'])*100:+.2f}] pp; "
            f"exact McNemar p={float(ah_pair['mcnemar_exact_two_sided_p']):.6g}."
        ),
        "",
        "## 3. Threshold-independent ranking uncertainty",
        "",
        (
            f"- ROC-AUC: **{float(roc['point_estimate']):.4f} "
            f"[{float(roc['ci_lower']):.4f}, {float(roc['ci_upper']):.4f}]**."
        ),
        (
            f"- Average Precision: **{float(ap['point_estimate']):.4f} "
            f"[{float(ap['ci_lower']):.4f}, {float(ap['ci_upper']):.4f}]**."
        ),
        (
            f"- PR-AUC (trapezoidal): **{float(pr['point_estimate']):.4f} "
            f"[{float(pr['ci_lower']):.4f}, {float(pr['ci_upper']):.4f}]**."
        ),
        "",
        "## 4. Publication interpretation",
        "",
        (
            "The frozen evidence supports a large paired recovery in AH60 "
            "attack recall after adding BHP60 to HN120, while the observed "
            "Benign Holdout60 accuracy reduction is small and was not "
            "statistically significant under the exact paired McNemar test."
        ),
        (
            "The ranking metrics remain strong under stratified bootstrap "
            "uncertainty analysis, indicating that the 0.5-threshold recall "
            "result should be interpreted separately from threshold-independent "
            "ranking quality."
        ),
        (
            "All conclusions remain conditional on the evaluated frozen sample "
            "sets and should not be interpreted as guarantees for arbitrary "
            "future prompt distributions."
        ),
        "",
        "## E2 status",
        "",
        "**E2 Statistical Uncertainty Analysis: COMPLETE.**",
        "",
        "Next planned publication-readiness node: **E3 Independent External Validation**.",
    ]

    CONCLUSIONS_FILE.write_text("\n".join(lines), encoding="utf-8")

    manifest_items = [
        ("task1_core_ci", "input", TASK1_FILE),
        ("task2a_paired_comparison", "input", TASK2A_FILE),
        ("task2b_ranking_bootstrap", "input", TASK2B_FILE),
        ("final_statistical_evidence_table", "output", FINAL_TABLE),
        ("paired_effect_evidence", "output", PAIRED_TABLE),
        ("ranking_uncertainty_evidence", "output", RANKING_TABLE),
        ("e2_statistical_conclusions", "output", CONCLUSIONS_FILE),
    ]

    manifest = []
    for name, role, path in manifest_items:
        manifest.append({
            "artifact": name,
            "role": role,
            "path": str(path),
            "sha256": sha256(path),
        })

    pd.DataFrame(manifest).to_csv(
        MANIFEST_FILE, index=False, encoding="utf-8-sig"
    )

    print("\nFinal statistical evidence:")
    print(
        final_table[
            ["evaluation", "estimate", "ci_lower", "ci_upper",
             "uncertainty_method"]
        ].to_string(index=False)
    )

    print("\nPaired effect evidence:")
    print(
        paired_table[
            ["dataset", "reference_estimate", "target_estimate",
             "difference_percentage_points",
             "paired_bootstrap_ci_lower_pp",
             "paired_bootstrap_ci_upper_pp",
             "mcnemar_exact_two_sided_p"]
        ].to_string(index=False)
    )

    print("\nGenerated files:")
    for p in [
        FINAL_TABLE, PAIRED_TABLE, RANKING_TABLE,
        CONCLUSIONS_FILE, MANIFEST_FILE
    ]:
        print(f"- {p.resolve()}")

    print("\nE2 Task3 completed successfully.")
    print("E2 Statistical Uncertainty Analysis is now COMPLETE.")
    print("Next: E3 Independent External Validation.")


if __name__ == "__main__":
    main()
