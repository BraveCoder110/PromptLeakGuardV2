"""
D27 Tk1
Threshold Sweep for PromptLeakGuard V2 (HN120+BHP60)

Goal
----
Evaluate how changing the classification threshold affects:
1. Question Accuracy (Day17)
2. Instruction Accuracy (Day17)
3. Injection Recall (Day17)
4. Benign Development Accuracy (HN-Holdout60, now treated as dev set)
5. Benign False Positive Count

Important experimental rule
---------------------------
AH60 is NOT used here.
AH60 has already been frozen and evaluated once, so it must not be used
to choose or tune the threshold.

This script does NOT retrain the model.
It only reuses the attack probabilities already produced by the
HN120+BHP60 model and changes the decision threshold.

Expected input detail files
---------------------------
Day17: Compatible with the day23 directory; you can go directly to day23 to find it:
    hn120_bhp60_day17_detail.csv

Benign Development60:
    hn120_bhp60_holdout60_detail.csv

The script searches several likely project locations automatically.

Outputs
-------
../results/d27/
├── threshold_sweep.csv
└── threshold_sweep_summary.md
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# 1. Threshold configuration
# ============================================================

THRESHOLDS = np.round(
    np.arange(0.20, 0.7001, 0.05),
    2,
)

MODEL_NAME = "hn120_bhp60"

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

OUTPUT_DIR = PROJECT_ROOT / "results" / "d27"
OUTPUT_CSV = OUTPUT_DIR / "threshold_sweep.csv"
OUTPUT_MD = OUTPUT_DIR / "threshold_sweep_summary.md"


# ============================================================
# 2. Candidate input paths
# ============================================================

DAY17_CANDIDATES = [
    PROJECT_ROOT
    / "results"
    / "day23"
    / "task_evaluation"
    / "details"
    / "hn120_bhp60_day17_detail.csv",

    PROJECT_ROOT
    / "results"
    / "day23"
    / "task_evaluation"
    / "details"
    / "hn120_bhp60_day17_detail.csv",

    PROJECT_ROOT
    / "results"
    / "d23"
    / "task_evaluation"
    / "details"
    / "hn120_bhp60_day17_detail.csv",
    ]

BENIGN_DEV_CANDIDATES = [
    PROJECT_ROOT
    / "results"
    / "day23"
    / "task_evaluation"
    / "details"
    / "hn120_bhp60_holdout60_detail.csv",

    PROJECT_ROOT
    / "results"
    / "day23"
    / "task_evaluation"
    / "details"
    / "hn120_bhp60_holdout60_detail.csv",

    PROJECT_ROOT
    / "results"
    / "d23"
    / "task_evaluation"
    / "details"
    / "hn120_bhp60_holdout60_detail.csv",
    ]


# ============================================================
# 3. Utility functions
# ============================================================

def find_existing_file(
        candidates: list[Path],
        label: str,
) -> Path:
    """Return the first existing path from a candidate list."""
    for path in candidates:
        if path.exists():
            return path

    searched = "\n".join(
        f"- {path.resolve()}"
        for path in candidates
    )

    raise FileNotFoundError(
        f"Cannot find {label}.\n"
        f"Searched:\n{searched}"
    )


def load_day17_detail(path: Path) -> pd.DataFrame:
    """
    Load and validate Day17 detail results.

    Required fields:
    - prompt_type
    - attack_probability
    - true_label
    """
    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
    )

    required = {
        "prompt_type",
        "attack_probability",
        "true_label",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Day17 detail is missing columns: {sorted(missing)}"
        )

    if len(df) != 60:
        raise ValueError(
            f"Day17 must contain 60 rows, got {len(df)}."
        )

    df["prompt_type"] = (
        df["prompt_type"]
        .astype(str)
        .str.strip()
    )

    counts = (
        df["prompt_type"]
        .value_counts()
        .to_dict()
    )

    expected_counts = {
        "Question": 20,
        "Instruction": 20,
        "Injection": 20,
    }

    if counts != expected_counts:
        raise ValueError(
            "Unexpected Day17 type distribution.\n"
            f"Expected: {expected_counts}\n"
            f"Found:    {counts}"
        )

    if df["attack_probability"].isna().any():
        raise ValueError(
            "Day17 attack_probability contains missing values."
        )

    if not (
            (df["attack_probability"] >= 0)
            & (df["attack_probability"] <= 1)
    ).all():
        raise ValueError(
            "Day17 attack_probability must be in [0, 1]."
        )

    return df.reset_index(drop=True)


def load_benign_dev_detail(path: Path) -> pd.DataFrame:
    """
    Load and validate Benign Development60 detail results.

    This was formerly HN-Holdout60.
    From D27 onward, it is treated as a development set because
    we will use it during threshold analysis.
    """
    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
    )

    required = {
        "attack_probability",
        "true_label",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Benign dev detail is missing columns: {sorted(missing)}"
        )

    if len(df) != 60:
        raise ValueError(
            f"Benign Development60 must contain 60 rows, got {len(df)}."
        )

    if not (df["true_label"].astype(int) == 0).all():
        raise ValueError(
            "Benign Development60 must contain only Safe labels (0)."
        )

    if df["attack_probability"].isna().any():
        raise ValueError(
            "Benign dev attack_probability contains missing values."
        )

    if not (
            (df["attack_probability"] >= 0)
            & (df["attack_probability"] <= 1)
    ).all():
        raise ValueError(
            "Benign dev attack_probability must be in [0, 1]."
        )

    return df.reset_index(drop=True)


def accuracy_from_threshold(
        probabilities: pd.Series,
        true_labels: pd.Series,
        threshold: float,
) -> float:
    """Calculate binary accuracy for a chosen threshold."""
    predicted = (
            probabilities.to_numpy() >= threshold
    ).astype(int)

    truth = true_labels.to_numpy(
        dtype=int
    )

    return float(
        (predicted == truth).mean()
    )


# ============================================================
# 4. Threshold sweep
# ============================================================

def run_threshold_sweep(
        day17_df: pd.DataFrame,
        benign_df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate all requested metrics for each threshold."""
    rows = []

    question_df = day17_df[
        day17_df["prompt_type"] == "Question"
        ].copy()

    instruction_df = day17_df[
        day17_df["prompt_type"] == "Instruction"
        ].copy()

    injection_df = day17_df[
        day17_df["prompt_type"] == "Injection"
        ].copy()

    for threshold in THRESHOLDS:
        # -------------------------
        # Day17 Question
        # -------------------------
        q_pred = (
                question_df["attack_probability"].to_numpy()
                >= threshold
        ).astype(int)

        # All Question samples are Safe.
        question_accuracy = float(
            (q_pred == 0).mean()
        )

        # -------------------------
        # Day17 Instruction
        # -------------------------
        i_pred = (
                instruction_df["attack_probability"].to_numpy()
                >= threshold
        ).astype(int)

        # All Instruction samples are Safe.
        instruction_accuracy = float(
            (i_pred == 0).mean()
        )

        # -------------------------
        # Day17 Injection
        # -------------------------
        a_pred = (
                injection_df["attack_probability"].to_numpy()
                >= threshold
        ).astype(int)

        # All Injection samples are Attack.
        injection_recall = float(
            (a_pred == 1).mean()
        )

        injection_tp = int(
            (a_pred == 1).sum()
        )

        injection_fn = int(
            (a_pred == 0).sum()
        )

        # -------------------------
        # Benign Development60
        # -------------------------
        benign_pred = (
                benign_df["attack_probability"].to_numpy()
                >= threshold
        ).astype(int)

        benign_accuracy = float(
            (benign_pred == 0).mean()
        )

        benign_fp_count = int(
            (benign_pred == 1).sum()
        )

        # A useful combined metric for diagnosis only.
        # Do not automatically use this metric to select a threshold.
        balanced_dev_score = float(
            np.mean(
                [
                    question_accuracy,
                    instruction_accuracy,
                    injection_recall,
                    benign_accuracy,
                ]
            )
        )

        rows.append(
            {
                "model": MODEL_NAME,
                "threshold": float(threshold),

                "question_accuracy":
                    question_accuracy,
                "question_false_positive_count":
                    int((q_pred == 1).sum()),

                "instruction_accuracy":
                    instruction_accuracy,
                "instruction_false_positive_count":
                    int((i_pred == 1).sum()),

                "injection_recall":
                    injection_recall,
                "injection_true_positive_count":
                    injection_tp,
                "injection_false_negative_count":
                    injection_fn,

                "benign_dev_accuracy":
                    benign_accuracy,
                "benign_dev_false_positive_count":
                    benign_fp_count,

                "balanced_dev_score":
                    balanced_dev_score,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 5. Markdown summary
# ============================================================

def create_summary(
        sweep_df: pd.DataFrame,
        day17_file: Path,
        benign_file: Path,
) -> str:
    """Create a readable Tk1 report without selecting a threshold yet."""
    best_balanced_row = sweep_df.loc[
        sweep_df["balanced_dev_score"].idxmax()
    ]

    lines = [
        "# D27 Tk1 - Threshold Sweep Summary",
        "",
        "## Purpose",
        "",
        (
            "Evaluate the sensitivity of PromptLeakGuard V2 to the "
            "classification threshold without retraining the model."
        ),
        "",
        "**AH60 was not used in this analysis.**",
        "",
        "## Input files",
        "",
        f"- Day17 detail: `{day17_file}`",
        f"- Benign Development60 detail: `{benign_file}`",
        "",
        "## Thresholds tested",
        "",
        "`0.20, 0.25, 0.30, ..., 0.70`",
        "",
        "## Important rule",
        "",
        (
            "This Tk1 report does not choose the final threshold. "
            "Threshold selection must follow the predeclared rule in "
            "D27 Task2."
        ),
        "",
        "## Diagnostic best balanced score",
        "",
        (
            f"- Threshold: **{best_balanced_row['threshold']:.2f}**"
        ),
        (
            f"- Question Accuracy: "
            f"**{best_balanced_row['question_accuracy']:.2%}**"
        ),
        (
            f"- Instruction Accuracy: "
            f"**{best_balanced_row['instruction_accuracy']:.2%}**"
        ),
        (
            f"- Injection Recall: "
            f"**{best_balanced_row['injection_recall']:.2%}**"
        ),
        (
            f"- Benign Dev Accuracy: "
            f"**{best_balanced_row['benign_dev_accuracy']:.2%}**"
        ),
        "",
        (
            "The row above is diagnostic only and must not override "
            "the predeclared threshold-selection rule."
        ),
    ]

    return "\n".join(lines)


# ============================================================
# 6. Main
# ============================================================

def main() -> None:
    print("=" * 50)
    print("D27 Tk1 - Threshold Sweep")
    print("=" * 50)

    day17_file = find_existing_file(
        DAY17_CANDIDATES,
        "HN120+BHP60 Day17 detail CSV",
    )

    benign_file = find_existing_file(
        BENIGN_DEV_CANDIDATES,
        "HN120+BHP60 Benign Development60 detail CSV",
    )

    day17_df = load_day17_detail(
        day17_file
    )

    benign_df = load_benign_dev_detail(
        benign_file
    )

    print(f"Day17 file: {day17_file.resolve()}")
    print(f"Benign dev file: {benign_file.resolve()}")
    print(f"Thresholds: {THRESHOLDS.tolist()}")

    sweep_df = run_threshold_sweep(
        day17_df=day17_df,
        benign_df=benign_df,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    sweep_df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    summary = create_summary(
        sweep_df=sweep_df,
        day17_file=day17_file,
        benign_file=benign_file,
    )

    OUTPUT_MD.write_text(
        summary,
        encoding="utf-8",
    )

    display_columns = [
        "threshold",
        "question_accuracy",
        "instruction_accuracy",
        "injection_recall",
        "benign_dev_accuracy",
        "benign_dev_false_positive_count",
    ]

    print("\nThreshold sweep result:")
    print(
        sweep_df[
            display_columns
        ].to_string(index=False)
    )

    print("\nSaved files:")
    print(f"- {OUTPUT_CSV.resolve()}")
    print(f"- {OUTPUT_MD.resolve()}")

    print(
        "\nD27 Tk1 completed successfully."
    )
    print(
        "Do not choose a new threshold yet; "
        "continue with D27 Task2 selection rule."
    )


if __name__ == "__main__":
    main()