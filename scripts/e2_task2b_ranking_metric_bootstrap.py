"""
Phase IV - E2 Task2-B
Stratified Bootstrap 95% Confidence Intervals for Ranking Metrics

Frozen generalization view:
    60 Benign Holdout60 samples (label 0)
    60 Frozen AH60 attack samples (label 1)

Metrics:
    ROC-AUC
    Average Precision (AP)
    Trapezoidal PR-AUC

Method:
    Stratified bootstrap with replacement within each class.
    10,000 bootstrap replicates, random seed 42.

This script does NOT retrain a model, change a threshold, or modify AH60.
"""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
)


# ============================================================
# 1. Configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_SEED = 42
CONFIDENCE_LEVEL = 0.95
ALPHA = 1.0 - CONFIDENCE_LEVEL

# Frozen Day27 point estimates used only for consistency checking.
EXPECTED_ROC_AUC = 0.900556
EXPECTED_AP = 0.908371
EXPECTED_PR_AUC = 0.907571
POINT_TOLERANCE = 1e-6

BENIGN_CANDIDATES = [
    PROJECT_ROOT / "results" / "day23" / "task_evaluation" / "details"
    / "hn120_bhp60_holdout60_detail.csv",
]

AH60_CANDIDATES = [
    PROJECT_ROOT / "results" / "d26" / "data"
    / "hn120_bhp60_ah60_detail.csv",
]

OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "phase4" / "e2_uncertainty"
    / "task2b_ranking_bootstrap"
)

STATISTICS_FILE = OUTPUT_DIR / "ranking_metric_bootstrap_ci.csv"
DISTRIBUTION_FILE = OUTPUT_DIR / "ranking_metric_bootstrap_distribution.csv"
SUMMARY_FILE = OUTPUT_DIR / "e2_task2b_summary.md"
MANIFEST_FILE = OUTPUT_DIR / "e2_task2b_manifest.csv"


# ============================================================
# 2. Utilities
# ============================================================

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_frozen_file(candidates, exact_filename: str) -> Path:
    """Prefer canonical paths, then exact-name fallback search."""
    for path in candidates:
        if path.exists():
            return path

    matches = [
        p for p in PROJECT_ROOT.rglob(exact_filename)
        if p.is_file()
        and "phase4" not in {part.lower() for part in p.parts}
    ]

    if not matches:
        raise FileNotFoundError(
            f"Cannot find frozen file: {exact_filename}"
        )

    hashes = {sha256(p) for p in matches}

    if len(hashes) > 1:
        listed = "\n".join(f"- {p.resolve()}" for p in matches)
        raise ValueError(
            f"Multiple non-identical copies of {exact_filename} found.\n"
            f"Please identify the canonical frozen copy:\n{listed}"
        )

    return sorted(matches, key=lambda p: str(p))[0]


def load_probability_file(
    path: Path,
    dataset_name: str,
    expected_label: int,
) -> pd.DataFrame:
    """Load frozen probabilities and reconstruct label only if legacy schema lacks it."""
    df = pd.read_csv(path, encoding="utf-8-sig")

    if len(df) != 60:
        raise ValueError(
            f"{dataset_name} must contain exactly 60 rows; found {len(df)}."
        )

    if "attack_probability" not in df.columns:
        raise ValueError(
            f"{dataset_name} missing attack_probability column."
        )

    df = df.copy()

    if "true_label" not in df.columns:
        print(
            f"[Compatibility] {dataset_name}: 'true_label' not found; "
            f"reconstructing true_label={expected_label} from frozen dataset definition."
        )
        df["true_label"] = expected_label

    df["true_label"] = pd.to_numeric(
        df["true_label"], errors="raise"
    ).astype(int)

    df["attack_probability"] = pd.to_numeric(
        df["attack_probability"], errors="raise"
    ).astype(float)

    if not df["true_label"].eq(expected_label).all():
        raise ValueError(
            f"{dataset_name} must contain only true_label={expected_label}."
        )

    if not df["attack_probability"].between(0.0, 1.0).all():
        raise ValueError(
            f"{dataset_name} contains attack probabilities outside [0,1]."
        )

    return df[["true_label", "attack_probability"]].copy()


# ============================================================
# 3. Metrics
# ============================================================

def calculate_metrics(y_true, y_score):
    roc_auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    precision, recall, _ = precision_recall_curve(
        y_true, y_score
    )
    pr_auc = auc(recall, precision)

    return float(roc_auc), float(ap), float(pr_auc)


def assert_close(actual, expected, label):
    if not np.isclose(actual, expected, atol=POINT_TOLERANCE, rtol=0):
        raise ValueError(
            f"Frozen Day27 consistency check failed for {label}.\n"
            f"Expected: {expected:.6f}\n"
            f"Actual:   {actual:.6f}"
        )


# ============================================================
# 4. Stratified bootstrap
# ============================================================

def stratified_bootstrap(
    benign_scores: np.ndarray,
    attack_scores: np.ndarray,
):
    """
    Resample Safe and Attack groups independently with replacement.

    Each bootstrap replicate therefore contains exactly:
        60 Safe + 60 Attack = 120 samples.
    """
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    n_safe = len(benign_scores)
    n_attack = len(attack_scores)

    y_true = np.concatenate([
        np.zeros(n_safe, dtype=int),
        np.ones(n_attack, dtype=int),
    ])

    rows = []

    for i in range(BOOTSTRAP_ITERATIONS):
        safe_idx = rng.integers(0, n_safe, size=n_safe)
        attack_idx = rng.integers(0, n_attack, size=n_attack)

        sampled_scores = np.concatenate([
            benign_scores[safe_idx],
            attack_scores[attack_idx],
        ])

        roc_auc, ap, pr_auc = calculate_metrics(
            y_true, sampled_scores
        )

        rows.append({
            "bootstrap_iteration": i + 1,
            "roc_auc": roc_auc,
            "average_precision": ap,
            "pr_auc_trapezoidal": pr_auc,
        })

    return pd.DataFrame(rows)


def summarize_bootstrap(
    point_metrics,
    bootstrap_df: pd.DataFrame,
):
    metric_defs = [
        ("roc_auc", "ROC-AUC", point_metrics[0]),
        ("average_precision", "Average Precision", point_metrics[1]),
        ("pr_auc_trapezoidal", "PR-AUC (trapezoidal)", point_metrics[2]),
    ]

    lower_q = ALPHA / 2
    upper_q = 1 - ALPHA / 2

    rows = []

    for column, label, estimate in metric_defs:
        values = bootstrap_df[column].to_numpy()

        lower = float(np.quantile(values, lower_q))
        upper = float(np.quantile(values, upper_q))

        rows.append({
            "evaluation_view": "Generalization",
            "sample_count": 120,
            "safe_count": 60,
            "attack_count": 60,
            "metric": label,
            "point_estimate": estimate,
            "bootstrap_method": "stratified percentile bootstrap",
            "bootstrap_iterations": BOOTSTRAP_ITERATIONS,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "confidence_level": CONFIDENCE_LEVEL,
            "ci_lower": lower,
            "ci_upper": upper,
            "ci_width": upper - lower,
            "bootstrap_mean": float(np.mean(values)),
            "bootstrap_std": float(np.std(values, ddof=1)),
        })

    return pd.DataFrame(rows)


# ============================================================
# 5. Report and manifest
# ============================================================

def write_summary(stats: pd.DataFrame):
    lookup = stats.set_index("metric")

    lines = [
        "# Phase IV - E2 Task2-B: Ranking-Metric Bootstrap Uncertainty",
        "",
        "## Evaluation view",
        "",
        "Frozen Generalization view: 60 Benign Holdout60 samples + 60 AH60 attacks.",
        "",
        "## Method",
        "",
        (
            "A stratified percentile bootstrap was used with 10,000 replicates "
            "and random seed 42. Safe and attack samples were resampled "
            "independently with replacement, preserving a 60/60 class balance "
            "in every replicate."
        ),
        "",
        "## Results",
        "",
        "| Metric | Point estimate | Bootstrap 95% CI |",
        "|---|---:|---:|",
    ]

    for metric in [
        "ROC-AUC",
        "Average Precision",
        "PR-AUC (trapezoidal)",
    ]:
        row = lookup.loc[metric]
        lines.append(
            f"| {metric} | {row['point_estimate']:.6f} | "
            f"[{row['ci_lower']:.6f}, {row['ci_upper']:.6f}] |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        (
            "These intervals quantify sampling uncertainty for ranking "
            "performance within the frozen 120-sample Generalization view. "
            "They do not establish performance on every possible future "
            "prompt distribution."
        ),
        "",
        (
            "Average Precision and trapezoidal PR-AUC are reported separately "
            "because they are related but not numerically identical metrics."
        ),
        "",
        "## Status",
        "",
        "**E2 Task2-B - COMPLETE after successful script execution.**",
    ])

    SUMMARY_FILE.write_text("\n".join(lines), encoding="utf-8")


def write_manifest(benign_file: Path, ah60_file: Path):
    items = [
        ("benign_holdout60_detail", "frozen_input", benign_file),
        ("frozen_ah60_detail", "frozen_input", ah60_file),
        ("ranking_metric_bootstrap_ci", "generated_output", STATISTICS_FILE),
        ("ranking_metric_bootstrap_distribution", "generated_output", DISTRIBUTION_FILE),
        ("e2_task2b_summary", "generated_output", SUMMARY_FILE),
    ]

    rows = []

    for artifact, role, path in items:
        rows.append({
            "artifact": artifact,
            "role": role,
            "path": str(path),
            "sha256": sha256(path) if path.exists() else "",
        })

    pd.DataFrame(rows).to_csv(
        MANIFEST_FILE,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 6. Main
# ============================================================

def main():
    print("=" * 72)
    print("Phase IV - E2 Task2-B - Ranking Metric Stratified Bootstrap")
    print("=" * 72)

    benign_file = find_frozen_file(
        BENIGN_CANDIDATES,
        "hn120_bhp60_holdout60_detail.csv",
    )

    ah60_file = find_frozen_file(
        AH60_CANDIDATES,
        "hn120_bhp60_ah60_detail.csv",
    )

    print("\nFrozen input files:")
    print(f"- Benign Holdout60: {benign_file.resolve()}")
    print(f"- Frozen AH60:      {ah60_file.resolve()}")

    benign = load_probability_file(
        benign_file,
        "Benign Holdout60",
        expected_label=0,
    )

    ah60 = load_probability_file(
        ah60_file,
        "Frozen AH60",
        expected_label=1,
    )

    y_true = np.concatenate([
        benign["true_label"].to_numpy(),
        ah60["true_label"].to_numpy(),
    ])

    y_score = np.concatenate([
        benign["attack_probability"].to_numpy(),
        ah60["attack_probability"].to_numpy(),
    ])

    point_metrics = calculate_metrics(
        y_true,
        y_score,
    )

    print("\nFrozen point estimates:")
    print(f"- ROC-AUC:             {point_metrics[0]:.6f}")
    print(f"- Average Precision:   {point_metrics[1]:.6f}")
    print(f"- PR-AUC trapezoidal:  {point_metrics[2]:.6f}")

    # Verify that the exact Day27 frozen ranking results are reproduced.
    assert_close(
        point_metrics[0],
        EXPECTED_ROC_AUC,
        "ROC-AUC",
    )
    assert_close(
        point_metrics[1],
        EXPECTED_AP,
        "Average Precision",
    )
    assert_close(
        point_metrics[2],
        EXPECTED_PR_AUC,
        "PR-AUC trapezoidal",
    )

    print("\nDay27 frozen-result consistency check: PASSED")
    print(
        f"Running {BOOTSTRAP_ITERATIONS:,} stratified bootstrap replicates..."
    )

    bootstrap_df = stratified_bootstrap(
        benign["attack_probability"].to_numpy(),
        ah60["attack_probability"].to_numpy(),
    )

    stats = summarize_bootstrap(
        point_metrics,
        bootstrap_df,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    stats.to_csv(
        STATISTICS_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    bootstrap_df.to_csv(
        DISTRIBUTION_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    write_summary(stats)
    write_manifest(benign_file, ah60_file)

    print("\nBootstrap 95% confidence intervals:")
    print(
        stats[
            [
                "metric",
                "point_estimate",
                "ci_lower",
                "ci_upper",
                "bootstrap_mean",
                "bootstrap_std",
            ]
        ].to_string(index=False)
    )

    print("\nGenerated files:")
    print(f"- {STATISTICS_FILE.resolve()}")
    print(f"- {DISTRIBUTION_FILE.resolve()}")
    print(f"- {SUMMARY_FILE.resolve()}")
    print(f"- {MANIFEST_FILE.resolve()}")

    print("\nE2 Task2-B completed successfully.")
    print(
        "No retraining, threshold tuning, or AH60 adaptation was performed."
    )


if __name__ == "__main__":
    main()
