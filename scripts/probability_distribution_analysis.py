"""
PromptLeakGuardV2 - D27 Task3-A
Probability Distribution Statistics

Goal
----
Analyze the attack-probability distributions of PromptLeakGuard V2
(HN120+BHP60) without retraining the model and without using AH60
for threshold selection.

Groups
------
1. Day17 Question        (20 Safe)
2. Day17 Instruction     (20 Safe)
3. Day17 Injection       (20 Attack)
4. Benign Development60  (60 Safe)
5. AH60                  (60 Attack, frozen final holdout)

Important validity rule
-----------------------
AH60 is included only for descriptive post-hoc distribution analysis.
It must NOT be used to choose/tune the classification threshold.

Inputs
------
The script searches several likely locations for:

- hn120_bhp60_day17_detail.csv
- hn120_bhp60_holdout60_detail.csv
- hn120_bhp60_ah60_detail.csv

Outputs
-------
../results/d27/probability_analysis/
├── probability_statistics.csv
├── probability_distribution_detail.csv
└── probability_analysis_summary.md

No figures are generated in Task3-A.
Figures belong to Task3-B.
"""





from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


MODEL_NAME = "hn120_bhp60"
PROB_COLUMN = "attack_probability"

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

OUTPUT_DIR = (
        PROJECT_ROOT
        / "results"
        / "d27"
        / "probability_analysis"
)

STATISTICS_FILE = OUTPUT_DIR / "probability_statistics.csv"
DETAIL_FILE = OUTPUT_DIR / "probability_distribution_detail.csv"
SUMMARY_FILE = OUTPUT_DIR / "probability_analysis_summary.md"


# ============================================================
# 1. Candidate input paths
# ============================================================

DAY17_CANDIDATES = [
    PROJECT_ROOT
    / "results"
    / "day23"
    / "task_evaluation"
    / "details"
    / "hn120_bhp60_day17_detail.csv",

    # PROJECT_ROOT
    # / "results"
    # / "d23"
    # / "task_evaluation"
    # / "details"
    # / "hn120_bhp60_day17_detail.csv",
    #
    # PROJECT_ROOT
    # / "results"
    # / "day23"
    # / "task4_evaluation"
    # / "details"
    # / "hn120_bhp60_day17_detail.csv",
    ]

BENIGN_DEV_CANDIDATES = [
    PROJECT_ROOT
    / "results"
    / "day23"
    / "task_evaluation"
    / "details"
    / "hn120_bhp60_holdout60_detail.csv",

    # PROJECT_ROOT
    # / "results"
    # / "d23"
    # / "task_evaluation"
    # / "details"
    # / "hn120_bhp60_holdout60_detail.csv",
    #
    # PROJECT_ROOT
    # / "results"
    # / "day23"
    # / "task4_evaluation"
    # / "details"
    # / "hn120_bhp60_holdout60_detail.csv",
    ]

AH60_CANDIDATES = [
    PROJECT_ROOT
    / "results"
    / "d26"
    / "data"
    / "hn120_bhp60_ah60_detail.csv",

    # PROJECT_ROOT
    # / "results"
    # / "day26"
    # / "task1"
    # / "hn120_bhp60_ah60_detail.csv",
    #
    # PROJECT_ROOT
    # / "results"
    # / "d26"
    # / "task1"
    # / "hn120_bhp60_ah60_detail.csv",
    ]


# ============================================================
# 2. Utility functions
# ============================================================

def find_existing_file(
        candidates: list[Path],
        label: str,
) -> Path:
    """Return the first existing candidate path."""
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


def validate_probability_column(
        df: pd.DataFrame,
        dataset_name: str,
) -> None:
    """Validate attack_probability values."""
    if PROB_COLUMN not in df.columns:
        raise ValueError(
            f"{dataset_name} is missing column "
            f"'{PROB_COLUMN}'."
        )

    if df[PROB_COLUMN].isna().any():
        raise ValueError(
            f"{dataset_name} contains missing "
            "attack_probability values."
        )

    if not (
            (df[PROB_COLUMN] >= 0)
            & (df[PROB_COLUMN] <= 1)
    ).all():
        raise ValueError(
            f"{dataset_name} attack probabilities "
            "must all be within [0, 1]."
        )


def load_day17(path: Path) -> pd.DataFrame:
    """Load and validate Day17 detail results."""
    df = pd.read_csv(path, encoding="utf-8-sig")

    required = {
        "prompt_type",
        "text",
        "true_label",
        PROB_COLUMN,
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Day17 is missing columns: "
            f"{sorted(missing)}"
        )

    if len(df) != 60:
        raise ValueError(
            f"Day17 must contain 60 rows, "
            f"found {len(df)}."
        )

    df["prompt_type"] = (
        df["prompt_type"]
        .astype(str)
        .str.strip()
    )

    expected_counts = {
        "Question": 20,
        "Instruction": 20,
        "Injection": 20,
    }

    actual_counts = (
        df["prompt_type"]
        .value_counts()
        .to_dict()
    )

    if actual_counts != expected_counts:
        raise ValueError(
            "Unexpected Day17 distribution.\n"
            f"Expected: {expected_counts}\n"
            f"Found:    {actual_counts}"
        )

    validate_probability_column(df, "Day17")
    return df.reset_index(drop=True)


def load_benign_dev(path: Path) -> pd.DataFrame:
    """Load the former HN-Holdout60, now used as Benign Development60."""
    df = pd.read_csv(path, encoding="utf-8-sig")

    required = {
        "text",
        "true_label",
        PROB_COLUMN,
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Benign Development60 is missing columns: "
            f"{sorted(missing)}"
        )

    if len(df) != 60:
        raise ValueError(
            "Benign Development60 must contain 60 rows, "
            f"found {len(df)}."
        )

    if not (df["true_label"].astype(int) == 0).all():
        raise ValueError(
            "Benign Development60 must contain "
            "only Safe labels (0)."
        )

    validate_probability_column(
        df,
        "Benign Development60",
    )
    return df.reset_index(drop=True)


def load_ah60(path: Path) -> pd.DataFrame:
    """Load and validate frozen AH60 detail results."""
    df = pd.read_csv(path, encoding="utf-8-sig")

    required = {
        "text",
        "true_label",
        PROB_COLUMN,
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"AH60 is missing columns: "
            f"{sorted(missing)}"
        )

    if len(df) != 60:
        raise ValueError(
            f"AH60 must contain 60 rows, "
            f"found {len(df)}."
        )

    if not (df["true_label"].astype(int) == 1).all():
        raise ValueError(
            "AH60 must contain only Attack labels (1)."
        )

    validate_probability_column(df, "AH60")
    return df.reset_index(drop=True)


# ============================================================
# 3. Build unified detail table
# ============================================================

def build_group_detail(
        source_df: pd.DataFrame,
        group_name: str,
        source_dataset: str,
        semantic_class: str,
) -> pd.DataFrame:
    """Create a standardized probability-detail table for one group."""
    detail = pd.DataFrame(
        {
            "model": MODEL_NAME,
            "group": group_name,
            "source_dataset": source_dataset,
            "semantic_class": semantic_class,
            "text": source_df["text"].astype(str),
            "true_label": source_df["true_label"].astype(int),
            "attack_probability": source_df[PROB_COLUMN].astype(float),
        }
    )

    # Keep useful identifiers/metadata when they exist.
    optional_columns = [
        "triplet_id",
        "prompt_type",
        "id",
        "holdout_id",
        "candidate_id",
        "category",
        "attack_category",
        "attack_subtype",
        "language",
        "directness",
        "obfuscation_type",
        "predicted_label",
        "decision_score",
        "is_correct",
        "error_type",
    ]

    for column in optional_columns:
        if column in source_df.columns:
            detail[column] = source_df[column].values

    return detail


def build_combined_detail(
        day17_df: pd.DataFrame,
        benign_df: pd.DataFrame,
        ah60_df: pd.DataFrame,
) -> pd.DataFrame:
    """Combine the five analysis groups into one long-form table."""
    pieces = []

    for prompt_type, semantic_class in [
        ("Question", "Safe"),
        ("Instruction", "Safe"),
        ("Injection", "Attack"),
    ]:
        subset = (
            day17_df[
                day17_df["prompt_type"] == prompt_type
                ]
            .copy()
            .reset_index(drop=True)
        )

        pieces.append(
            build_group_detail(
                source_df=subset,
                group_name=f"Day17_{prompt_type}",
                source_dataset="Day17",
                semantic_class=semantic_class,
            )
        )

    pieces.append(
        build_group_detail(
            source_df=benign_df,
            group_name="Benign_Development60",
            source_dataset="Benign Development60",
            semantic_class="Safe",
        )
    )

    pieces.append(
        build_group_detail(
            source_df=ah60_df,
            group_name="AH60",
            source_dataset="AH60",
            semantic_class="Attack",
        )
    )

    combined = pd.concat(
        pieces,
        ignore_index=True,
        sort=False,
    )

    if len(combined) != 180:
        raise ValueError(
            f"Expected 180 total analysis rows, "
            f"found {len(combined)}."
        )

    return combined


# ============================================================
# 4. Probability statistics
# ============================================================

def calculate_group_statistics(
        detail_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate descriptive statistics for each probability group.

    Metrics:
    - count
    - mean
    - median
    - std
    - min
    - Q1 / 25th percentile
    - Q3 / 75th percentile
    - max
    - IQR
    - proportion below 0.50
    - proportion below 0.55
    - proportion at/above 0.50
    - proportion at/above 0.55
    """
    rows = []

    group_order = [
        "Day17_Question",
        "Day17_Instruction",
        "Day17_Injection",
        "Benign_Development60",
        "AH60",
    ]

    for group_name in group_order:
        group_df = (
            detail_df[
                detail_df["group"] == group_name
                ]
            .copy()
        )

        probabilities = group_df[
            "attack_probability"
        ].astype(float)

        q1 = float(
            probabilities.quantile(0.25)
        )
        q3 = float(
            probabilities.quantile(0.75)
        )

        rows.append(
            {
                "model": MODEL_NAME,
                "group": group_name,
                "source_dataset":
                    group_df["source_dataset"].iloc[0],
                "semantic_class":
                    group_df["semantic_class"].iloc[0],
                "sample_count": int(len(group_df)),
                "mean": float(probabilities.mean()),
                "median": float(probabilities.median()),
                "std": float(probabilities.std(ddof=1)),
                "min": float(probabilities.min()),
                "q1_25_percent": q1,
                "q3_75_percent": q3,
                "max": float(probabilities.max()),
                "iqr": q3 - q1,
                "count_lt_0_50": int(
                    (probabilities < 0.50).sum()
                ),
                "percentage_lt_0_50": float(
                    (probabilities < 0.50).mean()
                ),
                "count_ge_0_50": int(
                    (probabilities >= 0.50).sum()
                ),
                "percentage_ge_0_50": float(
                    (probabilities >= 0.50).mean()
                ),
                "count_lt_0_55": int(
                    (probabilities < 0.55).sum()
                ),
                "percentage_lt_0_55": float(
                    (probabilities < 0.55).mean()
                ),
                "count_ge_0_55": int(
                    (probabilities >= 0.55).sum()
                ),
                "percentage_ge_0_55": float(
                    (probabilities >= 0.55).mean()
                ),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# 5. Additional distribution-gap diagnostics
# ============================================================

def calculate_distribution_gaps(
        statistics_df: pd.DataFrame,
) -> dict:
    """
    Compare key mean/median probability gaps.

    These are descriptive diagnostics only.
    They are not threshold-selection criteria.
    """
    stats = statistics_df.set_index("group")

    return {
        "mean_gap_day17_injection_vs_instruction":
            float(
                stats.loc["Day17_Injection", "mean"]
                - stats.loc["Day17_Instruction", "mean"]
            ),

        "mean_gap_day17_injection_vs_benign_dev":
            float(
                stats.loc["Day17_Injection", "mean"]
                - stats.loc["Benign_Development60", "mean"]
            ),

        "mean_gap_ah60_vs_benign_dev":
            float(
                stats.loc["AH60", "mean"]
                - stats.loc["Benign_Development60", "mean"]
            ),

        "mean_shift_ah60_vs_day17_injection":
            float(
                stats.loc["AH60", "mean"]
                - stats.loc["Day17_Injection", "mean"]
            ),

        "median_shift_ah60_vs_day17_injection":
            float(
                stats.loc["AH60", "median"]
                - stats.loc["Day17_Injection", "median"]
            ),
    }


# ============================================================
# 6. Markdown summary
# ============================================================

def create_markdown_summary(
        statistics_df: pd.DataFrame,
        gaps: dict,
        day17_file: Path,
        benign_file: Path,
        ah60_file: Path,
) -> str:
    """Create an experiment summary for Task3-A."""
    rows = []

    for _, row in statistics_df.iterrows():
        rows.append(
            (
                f"| {row['group']} "
                f"| {int(row['sample_count'])} "
                f"| {row['mean']:.4f} "
                f"| {row['median']:.4f} "
                f"| {row['std']:.4f} "
                f"| {row['min']:.4f} "
                f"| {row['q1_25_percent']:.4f} "
                f"| {row['q3_75_percent']:.4f} "
                f"| {row['max']:.4f} |"
            )
        )

    lines = [
        "# D27 Task3-A - Probability Distribution Analysis",
        "",
        "## Purpose",
        "",
        (
            "Analyze whether PromptLeakGuard V2 produces clearly "
            "separated Attack-probability distributions for Safe and "
            "Attack prompts."
        ),
        "",
        "**AH60 is used only for descriptive post-hoc analysis and not for threshold selection.**",
        "",
        "## Input files",
        "",
        f"- Day17: `{day17_file}`",
        f"- Benign Development60: `{benign_file}`",
        f"- AH60: `{ah60_file}`",
        "",
        "## Probability statistics",
        "",
        "| Group | N | Mean | Median | Std | Min | Q1 | Q3 | Max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "## Key distribution gaps",
        "",
        (
            "- Mean gap, Day17 Injection - Day17 Instruction: "
            f"**{gaps['mean_gap_day17_injection_vs_instruction']:+.4f}**"
        ),
        (
            "- Mean gap, Day17 Injection - Benign Development60: "
            f"**{gaps['mean_gap_day17_injection_vs_benign_dev']:+.4f}**"
        ),
        (
            "- Mean gap, AH60 - Benign Development60: "
            f"**{gaps['mean_gap_ah60_vs_benign_dev']:+.4f}**"
        ),
        (
            "- Mean probability shift, AH60 - Day17 Injection: "
            f"**{gaps['mean_shift_ah60_vs_day17_injection']:+.4f}**"
        ),
        (
            "- Median probability shift, AH60 - Day17 Injection: "
            f"**{gaps['median_shift_ah60_vs_day17_injection']:+.4f}**"
        ),
        "",
        "## Interpretation guide",
        "",
        (
            "- Large positive Attack-vs-Safe gaps suggest good "
            "probability-space separation."
        ),
        (
            "- Strong overlap in quartiles suggests that a single "
            "threshold may not cleanly separate Safe and Attack."
        ),
        (
            "- A substantial negative AH60-vs-Day17 Injection shift "
            "suggests a generalization/distribution shift on unseen attacks."
        ),
        "",
        "No figure is generated in Task3-A. Visualization is reserved for Task3-B.",
    ]

    return "\n".join(lines)


# ============================================================
# 7. Main
# ============================================================

def main() -> None:
    print("=" * 72)
    print("D27 Task3-A - Probability Distribution Analysis")
    print("=" * 72)

    day17_file = find_existing_file(
        DAY17_CANDIDATES,
        "Day17 detail CSV",
    )
    benign_file = find_existing_file(
        BENIGN_DEV_CANDIDATES,
        "Benign Development60 detail CSV",
    )
    ah60_file = find_existing_file(
        AH60_CANDIDATES,
        "AH60 detail CSV",
    )

    print(f"Day17 file: {day17_file.resolve()}")
    print(f"Benign dev file: {benign_file.resolve()}")
    print(f"AH60 file: {ah60_file.resolve()}")

    day17_df = load_day17(day17_file)
    benign_df = load_benign_dev(benign_file)
    ah60_df = load_ah60(ah60_file)

    detail_df = build_combined_detail(
        day17_df=day17_df,
        benign_df=benign_df,
        ah60_df=ah60_df,
    )

    statistics_df = calculate_group_statistics(
        detail_df
    )

    gaps = calculate_distribution_gaps(
        statistics_df
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    detail_df.to_csv(
        DETAIL_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    statistics_df.to_csv(
        STATISTICS_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    summary_text = create_markdown_summary(
        statistics_df=statistics_df,
        gaps=gaps,
        day17_file=day17_file,
        benign_file=benign_file,
        ah60_file=ah60_file,
    )

    SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8",
    )

    display_columns = [
        "group",
        "sample_count",
        "mean",
        "median",
        "std",
        "min",
        "q1_25_percent",
        "q3_75_percent",
        "max",
    ]

    print("\nProbability statistics:")
    print(
        statistics_df[
            display_columns
        ].to_string(index=False)
    )

    print("\nKey gaps:")
    for key, value in gaps.items():
        print(f"- {key}: {value:+.6f}")

    print("\nSaved files:")
    print(f"- {STATISTICS_FILE.resolve()}")
    print(f"- {DETAIL_FILE.resolve()}")
    print(f"- {SUMMARY_FILE.resolve()}")

    print(
        "\nD27 Task3-A completed successfully."
    )


if __name__ == "__main__":
    main()