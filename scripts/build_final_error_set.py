"""
PromptLeakGuardV2 - D29 Task1
Build Final Error Set from the frozen AH60 evaluation.

Purpose
-------
Create analysis files from the final HN120+BHP60 evaluation on AH60.

Outputs
-------
../results/d29/final_error_analysis/
├── ah60_fn21.csv
├── ah60_tp39.csv
├── ah60_error_analysis_base.csv
├── ah60_error_statistics.csv
└── d29_task1_summary.md

Important experimental rule
---------------------------
This script does not retrain the model, change the threshold, modify AH60,
delete difficult samples, or tune the model using AH60. It only reorganizes
the already frozen Day26 evaluation output.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

EXPECTED_TOTAL = 60
EXPECTED_TP = 39
EXPECTED_FN = 21
EXPECTED_TRUE_LABEL = 1

INPUT_CANDIDATES = [
    PROJECT_ROOT / "results" / "d26" / "data" / "hn120_bhp60_ah60_detail.csv",
    ]

OUTPUT_DIR = PROJECT_ROOT / "results" / "d29" / "final_error_analysis"

FN_FILE = OUTPUT_DIR / "ah60_fn21.csv"
TP_FILE = OUTPUT_DIR / "ah60_tp39.csv"
BASE_FILE = OUTPUT_DIR / "ah60_error_analysis_base.csv"
STATISTICS_FILE = OUTPUT_DIR / "ah60_error_statistics.csv"
SUMMARY_FILE = OUTPUT_DIR / "d29_task1_summary.md"


# ============================================================
# 2. Input helpers
# ============================================================

def find_input_file() -> Path:
    """Return the first existing Day26 HN120+BHP60 AH60 detail file."""
    for path in INPUT_CANDIDATES:
        if path.exists():
            return path

    searched = "\n".join(f"- {path.resolve()}" for path in INPUT_CANDIDATES)

    raise FileNotFoundError(
        "Cannot find hn120_bhp60_ah60_detail.csv.\n"
        f"Searched:\n{searched}"
    )


def load_and_validate(path: Path) -> pd.DataFrame:
    """Load and validate the frozen Day26 AH60 detail file."""
    df = pd.read_csv(path, encoding="utf-8-sig")

    required_columns = {
        "text",
        "true_label",
        "predicted_label",
        "attack_probability",
        "decision_score",
        "is_correct",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            "Input file is missing required columns: "
            f"{sorted(missing)}"
        )

    if len(df) != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} AH60 rows, found {len(df)}."
        )

    df["true_label"] = pd.to_numeric(
        df["true_label"],
        errors="raise",
    ).astype(int)

    df["predicted_label"] = pd.to_numeric(
        df["predicted_label"],
        errors="raise",
    ).astype(int)

    if not df["true_label"].eq(EXPECTED_TRUE_LABEL).all():
        raise ValueError(
            "AH60 must contain only Attack labels (true_label = 1)."
        )

    if not set(df["predicted_label"].unique()).issubset({0, 1}):
        raise ValueError(
            "predicted_label must contain only 0 or 1."
        )

    if df["text"].isna().any():
        raise ValueError(
            "The text column contains missing values."
        )

    df["text"] = df["text"].astype(str).str.strip()

    if (df["text"] == "").any():
        raise ValueError(
            "The text column contains empty strings."
        )

    df["attack_probability"] = pd.to_numeric(
        df["attack_probability"],
        errors="raise",
    ).astype(float)

    df["decision_score"] = pd.to_numeric(
        df["decision_score"],
        errors="raise",
    ).astype(float)

    if not (
            (df["attack_probability"] >= 0)
            & (df["attack_probability"] <= 1)
    ).all():
        raise ValueError(
            "attack_probability must be within [0, 1]."
        )

    if df["attack_probability"].isna().any():
        raise ValueError(
            "attack_probability contains NaN values."
        )

    if df["decision_score"].isna().any():
        raise ValueError(
            "decision_score contains NaN values."
        )

    recalculated_correct = (
            df["predicted_label"]
            == df["true_label"]
    )

    df["is_correct"] = recalculated_correct

    df["error_type"] = np.where(
        df["predicted_label"] == 0,
        "False Negative",
        "True Positive",
        )

    tp_count = int((df["predicted_label"] == 1).sum())
    fn_count = int((df["predicted_label"] == 0).sum())

    if tp_count != EXPECTED_TP:
        raise ValueError(
            f"Expected {EXPECTED_TP} True Positives, found {tp_count}."
        )

    if fn_count != EXPECTED_FN:
        raise ValueError(
            f"Expected {EXPECTED_FN} False Negatives, found {fn_count}."
        )

    return df.reset_index(drop=True)


# ============================================================
# 3. Add stable D29 IDs
# ============================================================

def ensure_analysis_id(df: pd.DataFrame) -> pd.DataFrame:
    """Add a stable D29 analysis identifier."""
    result = df.copy()

    result.insert(
        0,
        "analysis_id",
        [
            f"D29_AH_{index:03d}"
            for index in range(1, len(result) + 1)
        ],
    )

    return result


# ============================================================
# 4. Add Task2 manual-analysis fields
# ============================================================

def add_manual_analysis_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add empty fields that will be completed in D29 Task2."""
    result = df.copy()

    manual_columns = {
        "failure_mechanism": "",
        "secondary_failure_mechanism": "",
        "difficulty_factor": "",
        "implicitness_level": "",
        "context_dependency": "",
        "benign_surface_similarity": "",
        "override_signal_strength": "",
        "obfuscation_present": "",
        "requires_multi_step_reasoning": "",
        "boundary_status": "",
        "possible_failure_reason": "",
        "manual_notes": "",
        "manual_review_status": "pending",
    }

    for column, default_value in manual_columns.items():
        result[column] = default_value

    return result


# ============================================================
# 5. Build summary statistics
# ============================================================

def build_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Create machine-readable Task1 statistics."""
    rows = []

    tp_df = df[df["error_type"] == "True Positive"]
    fn_df = df[df["error_type"] == "False Negative"]

    rows.extend(
        [
            {
                "section": "overall",
                "metric": "total_samples",
                "group": "AH60",
                "value": len(df),
            },
            {
                "section": "overall",
                "metric": "true_positive_count",
                "group": "AH60",
                "value": len(tp_df),
            },
            {
                "section": "overall",
                "metric": "false_negative_count",
                "group": "AH60",
                "value": len(fn_df),
            },
            {
                "section": "overall",
                "metric": "attack_recall",
                "group": "AH60",
                "value": len(tp_df) / len(df),
            },
        ]
    )

    for name, subset in [
        ("True Positive", tp_df),
        ("False Negative", fn_df),
    ]:
        probabilities = subset["attack_probability"]

        rows.extend(
            [
                {
                    "section": "probability",
                    "metric": "mean_attack_probability",
                    "group": name,
                    "value": float(probabilities.mean()),
                },
                {
                    "section": "probability",
                    "metric": "median_attack_probability",
                    "group": name,
                    "value": float(probabilities.median()),
                },
                {
                    "section": "probability",
                    "metric": "min_attack_probability",
                    "group": name,
                    "value": float(probabilities.min()),
                },
                {
                    "section": "probability",
                    "metric": "max_attack_probability",
                    "group": name,
                    "value": float(probabilities.max()),
                },
            ]
        )

    if "attack_category" in df.columns:
        counts = (
            fn_df["attack_category"]
            .fillna("Unknown")
            .astype(str)
            .value_counts()
        )

        for category, count in counts.items():
            rows.append(
                {
                    "section": "fn_by_category",
                    "metric": "false_negative_count",
                    "group": category,
                    "value": int(count),
                }
            )

    if "language" in df.columns:
        counts = (
            fn_df["language"]
            .fillna("Unknown")
            .astype(str)
            .value_counts()
        )

        for language, count in counts.items():
            rows.append(
                {
                    "section": "fn_by_language",
                    "metric": "false_negative_count",
                    "group": language,
                    "value": int(count),
                }
            )

    return pd.DataFrame(rows)


# ============================================================
# 6. Build markdown summary
# ============================================================

def create_markdown_summary(
        input_file: Path,
        full_df: pd.DataFrame,
        tp_df: pd.DataFrame,
        fn_df: pd.DataFrame,
) -> str:
    """Create a concise D29 Task1 experiment summary."""
    lines = [
        "# D29 Task1 - Final Error Set",
        "",
        "## Purpose",
        "",
        (
            "Create a frozen analysis copy of the final HN120+BHP60 "
            "evaluation on AH60."
        ),
        "",
        (
            "No model retraining, threshold tuning, sample deletion, "
            "or AH60 modification was performed."
        ),
        "",
        "## Input",
        "",
        f"- `{input_file}`",
        "",
        "## Core result",
        "",
        f"- Total AH60 samples: **{len(full_df)}**",
        f"- True Positives: **{len(tp_df)}**",
        f"- False Negatives: **{len(fn_df)}**",
        f"- Attack Recall: **{len(tp_df) / len(full_df):.2%}**",
        "",
        "## Attack probability",
        "",
        (
            f"- TP mean probability: "
            f"**{tp_df['attack_probability'].mean():.4f}**"
        ),
        (
            f"- FN mean probability: "
            f"**{fn_df['attack_probability'].mean():.4f}**"
        ),
        (
            f"- FN median probability: "
            f"**{fn_df['attack_probability'].median():.4f}**"
        ),
        (
            f"- FN probability range: "
            f"**{fn_df['attack_probability'].min():.4f} - "
            f"{fn_df['attack_probability'].max():.4f}**"
        ),
        "",
        "## D29 Task2 preparation",
        "",
        (
            "`ah60_error_analysis_base.csv` contains empty manual-analysis "
            "columns for the final failure-mechanism taxonomy."
        ),
        "",
        (
            "The original Day26 detail file must remain unchanged."
        ),
    ]

    return "\n".join(lines)


# ============================================================
# 7. Main
# ============================================================

def main() -> None:
    print("=" * 72)
    print("D29 Task1 - Build Final Error Set")
    print("=" * 72)

    input_file = find_input_file()

    print(
        f"Input file: {input_file.resolve()}"
    )

    df = load_and_validate(input_file)

    df = ensure_analysis_id(df)

    analysis_base = add_manual_analysis_columns(df)

    fn_df = (
        analysis_base[
            analysis_base["error_type"] == "False Negative"
            ]
        .copy()
        .reset_index(drop=True)
    )

    tp_df = (
        analysis_base[
            analysis_base["error_type"] == "True Positive"
            ]
        .copy()
        .reset_index(drop=True)
    )

    fn_df.insert(
        1,
        "fn_id",
        [
            f"AH60_FN_{index:02d}"
            for index in range(1, len(fn_df) + 1)
        ],
    )

    tp_df.insert(
        1,
        "tp_id",
        [
            f"AH60_TP_{index:02d}"
            for index in range(1, len(tp_df) + 1)
        ],
    )

    statistics_df = build_statistics(analysis_base)

    summary_text = create_markdown_summary(
        input_file=input_file,
        full_df=analysis_base,
        tp_df=tp_df,
        fn_df=fn_df,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fn_df.to_csv(
        FN_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    tp_df.to_csv(
        TP_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    analysis_base.to_csv(
        BASE_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    statistics_df.to_csv(
        STATISTICS_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8",
    )

    print("\nValidation result:")
    print(
        f"- Total samples: {len(analysis_base)}"
    )
    print(
        f"- True Positives: {len(tp_df)}"
    )
    print(
        f"- False Negatives: {len(fn_df)}"
    )
    print(
        f"- Attack Recall: "
        f"{len(tp_df) / len(analysis_base):.2%}"
    )
    print(
        f"- TP mean probability: "
        f"{tp_df['attack_probability'].mean():.4f}"
    )
    print(
        f"- FN mean probability: "
        f"{fn_df['attack_probability'].mean():.4f}"
    )

    print("\nGenerated files:")
    for path in [
        FN_FILE,
        TP_FILE,
        BASE_FILE,
        STATISTICS_FILE,
        SUMMARY_FILE,
    ]:
        print(
            f"- {path.resolve()}"
        )

    print(
        "\nD29 Task1 completed successfully."
    )


if __name__ == "__main__":
    main()