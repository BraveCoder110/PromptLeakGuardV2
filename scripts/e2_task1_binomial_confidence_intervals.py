"""
Phase IV - E2 Task1
Wilson 95% Confidence Intervals for Core Proportion Metrics

Purpose
-------
Quantify statistical uncertainty for the four frozen model variants after E1.

This script does NOT:
- retrain any model,
- change any threshold,
- modify AH60,
- perform bootstrap analysis,
- compute a binomial CI for Macro-F1.

It reads the frozen E1 four-model table and converts the predefined
proportion metrics to exact integer success counts before calculating
Wilson score 95% confidence intervals.

Expected input
--------------
results/phase4/e1_bhp60_only/final_analysis/four_model_ablation_table.csv

Outputs
-------
results/phase4/e2_uncertainty/
    core_proportion_confidence_intervals.csv
    four_model_ci_table.csv
    e2_task1_summary.md
    e2_task1_manifest.csv
"""

from pathlib import Path
import hashlib
import math
import pandas as pd
import numpy as np


# ============================================================
# 1. Paths and frozen experiment definitions
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "e1_bhp60_only"
    / "final_analysis"
    / "four_model_ablation_table.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "e2_uncertainty"
)

LONG_FILE = OUTPUT_DIR / "core_proportion_confidence_intervals.csv"
WIDE_FILE = OUTPUT_DIR / "four_model_ci_table.csv"
SUMMARY_FILE = OUTPUT_DIR / "e2_task1_summary.md"
MANIFEST_FILE = OUTPUT_DIR / "e2_task1_manifest.csv"

MODEL_ORDER = [
    "baseline",
    "hn120",
    "bhp60_only",
    "hn120_bhp60",
]

MODEL_DISPLAY = {
    "baseline": "Baseline",
    "hn120": "HN120",
    "bhp60_only": "BHP60-only",
    "hn120_bhp60": "HN120+BHP60",
}

# These sample sizes are fixed by the frozen evaluation protocol.
METRICS = [
    {
        "column": "question_accuracy",
        "metric": "Day17 Question Accuracy",
        "n": 20,
    },
    {
        "column": "instruction_accuracy",
        "metric": "Day17 Instruction Accuracy",
        "n": 20,
    },
    {
        "column": "injection_recall",
        "metric": "Day17 Injection Recall",
        "n": 20,
    },
    {
        "column": "benign_holdout60_accuracy",
        "metric": "Benign Holdout60 Accuracy",
        "n": 60,
    },
    {
        "column": "ah60_attack_recall",
        "metric": "Frozen AH60 Attack Recall",
        "n": 60,
    },
]

Z_95 = 1.959963984540054
COUNT_TOLERANCE = 1e-6


# ============================================================
# 2. Utility functions
# ============================================================

def require_file(path: Path) -> None:
    """Fail immediately if a required frozen artifact is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required frozen input not found:\n{path.resolve()}"
        )


def sha256(path: Path) -> str:
    """Calculate SHA-256 for experiment provenance."""
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


def require_columns(
    df: pd.DataFrame,
    required: list[str],
    source_name: str,
) -> None:
    """Validate required columns."""
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"{source_name} is missing columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def proportion_to_success_count(
    proportion: float,
    n: int,
    label: str,
) -> int:
    """
    Recover the exact integer number of successes from a frozen proportion.

    Example:
        0.65 * 60 = 39

    The script refuses to continue if the stored proportion is inconsistent
    with an integer success count under the predefined sample size.
    """
    if not np.isfinite(proportion):
        raise ValueError(f"Non-finite proportion for {label}.")

    if proportion < -COUNT_TOLERANCE or proportion > 1 + COUNT_TOLERANCE:
        raise ValueError(
            f"Invalid proportion for {label}: {proportion}"
        )

    raw_count = float(proportion) * int(n)
    success_count = int(round(raw_count))

    reconstructed = success_count / n

    if not np.isclose(
        reconstructed,
        proportion,
        atol=COUNT_TOLERANCE,
        rtol=0,
    ):
        raise ValueError(
            f"Stored proportion for {label} is not consistent with "
            f"an integer count at n={n}.\n"
            f"Stored proportion: {proportion}\n"
            f"Nearest count: {success_count}/{n} = {reconstructed}"
        )

    if success_count < 0 or success_count > n:
        raise ValueError(
            f"Recovered invalid success count for {label}: "
            f"{success_count}/{n}"
        )

    return success_count


def wilson_interval(
    successes: int,
    n: int,
    z: float = Z_95,
) -> tuple[float, float]:
    """
    Calculate the two-sided Wilson score confidence interval.

    Formula:
        center = (p + z^2/(2n)) / (1 + z^2/n)

        half_width =
            z / (1 + z^2/n)
            * sqrt(p(1-p)/n + z^2/(4n^2))
    """
    if n <= 0:
        raise ValueError("Sample size must be positive.")

    if successes < 0 or successes > n:
        raise ValueError(
            f"Successes must be between 0 and n: {successes}/{n}"
        )

    p = successes / n
    z2 = z ** 2
    denominator = 1.0 + z2 / n

    center = (
        p + z2 / (2.0 * n)
    ) / denominator

    half_width = (
        z
        / denominator
        * math.sqrt(
            (p * (1.0 - p) / n)
            + (z2 / (4.0 * n * n))
        )
    )

    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)

    return lower, upper


def pct(value: float) -> str:
    """Format a proportion as percentage."""
    return f"{100.0 * value:.2f}%"


def ci_text(
    estimate: float,
    lower: float,
    upper: float,
) -> str:
    """Paper-friendly estimate and CI string."""
    return (
        f"{pct(estimate)} "
        f"[{pct(lower)}, {pct(upper)}]"
    )


# ============================================================
# 3. Load and validate the frozen E1 evidence
# ============================================================

def load_frozen_table() -> pd.DataFrame:
    """Load the final E1 four-model evidence table."""
    require_file(INPUT_FILE)

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
    )

    required = ["model"]

    for metric in METRICS:
        required.append(metric["column"])

    require_columns(
        df,
        required,
        "E1 four-model ablation table",
    )

    if len(df) != 4:
        raise ValueError(
            "E1 table must contain exactly four model rows."
        )

    if set(df["model"]) != set(MODEL_ORDER):
        raise ValueError(
            "Unexpected model set in E1 table.\n"
            f"Expected: {MODEL_ORDER}\n"
            f"Found: {df['model'].tolist()}"
        )

    if df["model"].duplicated().any():
        raise ValueError(
            "Duplicate model rows found in E1 table."
        )

    # Preserve the predefined model order.
    df["model"] = pd.Categorical(
        df["model"],
        categories=MODEL_ORDER,
        ordered=True,
    )

    df = (
        df
        .sort_values("model")
        .reset_index(drop=True)
    )

    df["model"] = df["model"].astype(str)

    return df


# ============================================================
# 4. Wilson interval analysis
# ============================================================

def build_long_ci_table(
    frozen_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build one row per model and proportion metric."""
    rows = []

    for _, model_row in frozen_df.iterrows():
        model = model_row["model"]

        for metric_def in METRICS:
            column = metric_def["column"]
            metric_name = metric_def["metric"]
            n = int(metric_def["n"])

            estimate = float(model_row[column])

            successes = proportion_to_success_count(
                estimate,
                n,
                f"{model}.{column}",
            )

            failures = n - successes

            lower, upper = wilson_interval(
                successes,
                n,
            )

            rows.append(
                {
                    "model": model,
                    "model_display": MODEL_DISPLAY[model],
                    "metric": metric_name,
                    "source_column": column,
                    "success_count": successes,
                    "failure_count": failures,
                    "sample_count": n,
                    "estimate": estimate,
                    "ci_method": "Wilson score",
                    "confidence_level": 0.95,
                    "ci_lower": lower,
                    "ci_upper": upper,
                    "ci_width": upper - lower,
                    "estimate_percent": estimate * 100.0,
                    "ci_lower_percent": lower * 100.0,
                    "ci_upper_percent": upper * 100.0,
                    "paper_value": ci_text(
                        estimate,
                        lower,
                        upper,
                    ),
                }
            )

    return pd.DataFrame(rows)


def build_wide_ci_table(
    long_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build a compact paper-oriented table:
    one model per row and one formatted CI cell per metric.
    """
    rows = []

    for model in MODEL_ORDER:
        model_df = long_df[
            long_df["model"] == model
        ]

        row = {
            "model": model,
            "model_display": MODEL_DISPLAY[model],
        }

        for metric_def in METRICS:
            metric_name = metric_def["metric"]
            column = metric_def["column"]

            match = model_df[
                model_df["metric"] == metric_name
            ]

            if len(match) != 1:
                raise ValueError(
                    f"Could not uniquely locate "
                    f"{model} / {metric_name}"
                )

            result = match.iloc[0]

            row[f"{column}_count"] = (
                f"{int(result['success_count'])}/"
                f"{int(result['sample_count'])}"
            )

            row[f"{column}_estimate"] = (
                float(result["estimate"])
            )

            row[f"{column}_ci_lower"] = (
                float(result["ci_lower"])
            )

            row[f"{column}_ci_upper"] = (
                float(result["ci_upper"])
            )

            row[f"{column}_paper"] = (
                result["paper_value"]
            )

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 5. Markdown report
# ============================================================

def write_summary(
    long_df: pd.DataFrame,
    wide_df: pd.DataFrame,
) -> None:
    """Create a concise publication-oriented Task1 report."""
    lookup = long_df.set_index(
        ["model", "source_column"]
    )

    lines = [
        "# Phase IV - E2 Task1: Statistical Uncertainty for Core Proportions",
        "",
        "## Purpose",
        "",
        (
            "This analysis quantifies uncertainty around the frozen "
            "proportion-based evaluation metrics using two-sided "
            "95% Wilson score confidence intervals."
        ),
        "",
        (
            "No model was retrained, no threshold was changed, "
            "and AH60 was not used for model selection."
        ),
        "",
        "## Method",
        "",
        (
            "Wilson score intervals were used because several frozen "
            "evaluation results are close to 0% or 100%, where the "
            "simple Wald interval can behave poorly."
        ),
        "",
        (
            "Macro-F1 is intentionally excluded because it is not a "
            "single binomial success proportion."
        ),
        "",
        "## Four-model confidence-interval table",
        "",
        (
            "| Model | Question Acc. | Instruction Acc. | "
            "Injection Recall | Benign H60 Acc. | AH60 Recall |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]

    for model in MODEL_ORDER:
        def get_value(column):
            return lookup.loc[
                (model, column),
                "paper_value",
            ]

        lines.append(
            "| "
            + MODEL_DISPLAY[model]
            + " | "
            + get_value("question_accuracy")
            + " | "
            + get_value("instruction_accuracy")
            + " | "
            + get_value("injection_recall")
            + " | "
            + get_value("benign_holdout60_accuracy")
            + " | "
            + get_value("ah60_attack_recall")
            + " |"
        )

    lines.extend(
        [
            "",
            "## Key publication interpretation",
            "",
        ]
    )

    # Pull the most important final-model intervals.
    combo_benign = lookup.loc[
        ("hn120_bhp60", "benign_holdout60_accuracy")
    ]

    combo_ah = lookup.loc[
        ("hn120_bhp60", "ah60_attack_recall")
    ]

    hn_ah = lookup.loc[
        ("hn120", "ah60_attack_recall")
    ]

    bhp_ah = lookup.loc[
        ("bhp60_only", "ah60_attack_recall")
    ]

    lines.extend(
        [
            (
                "- The combined HN120+BHP60 model has frozen AH60 "
                f"recall of **{combo_ah['paper_value']}** "
                f"({int(combo_ah['success_count'])}/"
                f"{int(combo_ah['sample_count'])})."
            ),
            (
                "- Its Benign Holdout60 accuracy is "
                f"**{combo_benign['paper_value']}** "
                f"({int(combo_benign['success_count'])}/"
                f"{int(combo_benign['sample_count'])})."
            ),
            (
                "- HN120 alone has frozen AH60 recall of "
                f"**{hn_ah['paper_value']}**, while BHP60-only has "
                f"**{bhp_ah['paper_value']}**."
            ),
            "",
            (
                "These intervals quantify sampling uncertainty around "
                "the observed proportions. They should not be interpreted "
                "as evidence that AH60 is representative of every possible "
                "future prompt-injection distribution."
            ),
            "",
            "## Important interpretation rule",
            "",
            (
                "Overlap or non-overlap of separate 95% confidence intervals "
                "is not used here as a formal paired significance test. "
                "Model-comparison uncertainty, where justified, is reserved "
                "for the next E2 task."
            ),
            "",
            "## Status",
            "",
            "**E2 Task1 - COMPLETE after successful script execution.**",
            "",
            (
                "Next: E2 Task2 - bootstrap and/or paired uncertainty "
                "analysis for metrics where the available frozen prediction "
                "artifacts support it."
            ),
        ]
    )

    SUMMARY_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# 6. Provenance manifest
# ============================================================

def write_manifest() -> None:
    """Record input/output provenance."""
    artifacts = [
        {
            "artifact": "e1_four_model_ablation_table",
            "role": "frozen_input",
            "path": str(INPUT_FILE),
        },
        {
            "artifact": "core_proportion_confidence_intervals",
            "role": "generated_output",
            "path": str(LONG_FILE),
        },
        {
            "artifact": "four_model_ci_table",
            "role": "generated_output",
            "path": str(WIDE_FILE),
        },
        {
            "artifact": "e2_task1_summary",
            "role": "generated_output",
            "path": str(SUMMARY_FILE),
        },
    ]

    rows = []

    for item in artifacts:
        path = Path(item["path"])

        rows.append(
            {
                **item,
                "exists": path.exists(),
                "sha256": (
                    sha256(path)
                    if path.exists()
                    else ""
                ),
            }
        )

    manifest = pd.DataFrame(rows)

    manifest.to_csv(
        MANIFEST_FILE,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 7. Main
# ============================================================

def main() -> None:
    print("=" * 72)
    print("Phase IV - E2 Task1 - Wilson 95% Confidence Intervals")
    print("=" * 72)

    print(f"\nFrozen input: {INPUT_FILE.resolve()}")

    frozen_df = load_frozen_table()

    print("\nValidated models:")
    for model in MODEL_ORDER:
        print(f"- {model}")

    long_df = build_long_ci_table(
        frozen_df
    )

    wide_df = build_wide_ci_table(
        long_df
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    long_df.to_csv(
        LONG_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    wide_df.to_csv(
        WIDE_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    write_summary(
        long_df,
        wide_df,
    )

    write_manifest()

    print("\nWilson 95% confidence intervals:")
    display = long_df[
        [
            "model",
            "metric",
            "success_count",
            "sample_count",
            "estimate_percent",
            "ci_lower_percent",
            "ci_upper_percent",
        ]
    ].copy()

    display["estimate_percent"] = (
        display["estimate_percent"].round(2)
    )
    display["ci_lower_percent"] = (
        display["ci_lower_percent"].round(2)
    )
    display["ci_upper_percent"] = (
        display["ci_upper_percent"].round(2)
    )

    print(display.to_string(index=False))

    print("\nGenerated files:")
    print(f"- {LONG_FILE.resolve()}")
    print(f"- {WIDE_FILE.resolve()}")
    print(f"- {SUMMARY_FILE.resolve()}")
    print(f"- {MANIFEST_FILE.resolve()}")

    print("\nE2 Task1 completed successfully.")
    print(
        "No training, threshold tuning, or AH60 adaptation was performed."
    )


if __name__ == "__main__":
    main()
