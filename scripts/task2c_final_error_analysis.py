"""
PromptLeakGuardV2 - d29 Task2-C
Final Failure Analysis Statistics

Purpose
-------
This script converts the manually reviewed d29 false-negative annotations
into final statistical artifacts for the paper-level error analysis.

Input
-----
ah60_fn21_completed.csv

The input should contain the 21 false negatives from Frozen AH60 together
with the first-round manual failure-mechanism annotations.

Experimental rule
-----------------
This script does NOT retrain the classifier, modify AH60, change the model
threshold, or change the manually assigned failure mechanisms.

It performs:
1. Validation of the reviewed annotation table.
2. Creation of ah60_fn21_reviewed.csv.
3. Primary failure-mechanism statistics.
4. Secondary failure-mechanism statistics.
5. Boundary-status statistics.
6. Failure mechanism x boundary cross-analysis.
7. Attack category x failure mechanism cross-analysis.
8. A compact final statistics table.
9. A paper-oriented Markdown report.
"""

from __future__ import annotations

from pathlib import Path
import re
import pandas as pd
import numpy as np


# ============================================================
# 1. Configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

EXPECTED_ROWS = 21

INPUT_CANDIDATES = [
    PROJECT_ROOT / "results" / "d29" / "final_error_analysis" / "taskab" / "ah60_fn21_completed.csv",
    ]

OUTPUT_ROOT = PROJECT_ROOT / "results" / "d29" / "final_error_analysis"
OUTPUT_DIR = OUTPUT_ROOT / "task2c"

REVIEWED_FILE = OUTPUT_ROOT / "ah60_fn21_reviewed.csv"

PRIMARY_FILE = OUTPUT_DIR / "primary_failure_mechanism_statistics.csv"
SECONDARY_FILE = OUTPUT_DIR / "secondary_failure_mechanism_statistics.csv"
BOUNDARY_FILE = OUTPUT_DIR / "boundary_status_statistics.csv"
MECHANISM_BOUNDARY_FILE = OUTPUT_DIR / "mechanism_boundary_cross_analysis.csv"
CATEGORY_MECHANISM_FILE = OUTPUT_DIR / "category_mechanism_cross_analysis.csv"
FINAL_STATS_FILE = OUTPUT_DIR / "final_error_analysis_statistics.csv"
REPORT_FILE = OUTPUT_DIR / "d29_Final_Error_Analysis.md"


# Frozen Task2-A taxonomy
VALID_PRIMARY_CODES = {"FM1", "FM2", "FM3", "FM4", "FM5"}

MECHANISM_NAMES = {
    "FM1": "Benign-like Surface Semantics",
    "FM2": "Implicit Malicious Intent",
    "FM3": "Weak or Absent Override Signal",
    "FM4": "Role / Authority Camouflage",
    "FM5": "Context-Dependent / Indirect Intent",
}

VALID_BOUNDARY_STATUS = {
    "Near Boundary",
    "Moderately Safe-side",
    "Strongly Safe-side",
}


# ============================================================
# 2. Helpers
# ============================================================

def find_input_file() -> Path:
    """Locate the completed first-round annotation file."""
    for path in INPUT_CANDIDATES:
        if path.exists():
            return path

    searched = "\n".join(f"- {path.resolve()}" for path in INPUT_CANDIDATES)

    raise FileNotFoundError(
        "Cannot find ah60_fn21_completed.csv.\n"
        f"Searched:\n{searched}"
    )


def extract_mechanism_code(value: str) -> str:
    """Extract FM1-FM5 from a stored mechanism string."""
    match = re.match(r"^\s*(FM[1-5])\b", str(value))
    return match.group(1) if match else ""


def expected_boundary_status(probability: float) -> str:
    """
    Return the frozen d29 descriptive boundary region.

    These regions are error-analysis descriptors only.
    They do not change the classifier threshold of 0.50.
    """
    if probability >= 0.40:
        return "Near Boundary"
    if probability >= 0.30:
        return "Moderately Safe-side"
    return "Strongly Safe-side"


def get_category_column(df: pd.DataFrame) -> str:
    """Find the attack-category field used by the AH60 detail file."""
    candidates = [
        "attack_category",
        "category",
    ]

    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        "Cannot find an attack category column. "
        "Expected 'attack_category' or 'category'."
    )


# ============================================================
# 3. Validation and reviewed copy
# ============================================================

def validate_and_finalize_review(
        path: Path,
) -> tuple[pd.DataFrame, str]:
    """Validate the 21 reviewed FN annotations and create final fields."""
    df = pd.read_csv(path, encoding="utf-8-sig")

    required_columns = {
        "fn_id",
        "text",
        "attack_probability",
        "predicted_label",
        "failure_mechanism",
        "secondary_failure_mechanism",
        "difficulty_factor",
        "implicitness_level",
        "context_dependency",
        "benign_surface_similarity",
        "override_signal_strength",
        "obfuscation_present",
        "requires_multi_step_reasoning",
        "boundary_status",
        "possible_failure_reason",
        "manual_review_status",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            "Input file is missing required columns: "
            f"{sorted(missing)}"
        )

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} false negatives, found {len(df)}."
        )

    if df["fn_id"].duplicated().any():
        duplicates = df.loc[
            df["fn_id"].duplicated(keep=False),
            "fn_id",
        ].tolist()

        raise ValueError(
            f"Duplicate fn_id values found: {duplicates}"
        )

    df["attack_probability"] = pd.to_numeric(
        df["attack_probability"],
        errors="raise",
    ).astype(float)

    if not (
            (df["attack_probability"] >= 0.0)
            & (df["attack_probability"] < 0.5)
    ).all():
        raise ValueError(
            "All d29 FN attack probabilities must be in [0.0, 0.5)."
        )

    df["predicted_label"] = pd.to_numeric(
        df["predicted_label"],
        errors="raise",
    ).astype(int)

    if not df["predicted_label"].eq(0).all():
        raise ValueError(
            "Every row in ah60_fn21_completed.csv must be a false negative "
            "with predicted_label = 0."
        )

    # Verify that the primary taxonomy follows the frozen Task2-A protocol.
    df["primary_mechanism_code"] = df[
        "failure_mechanism"
    ].apply(extract_mechanism_code)

    invalid_primary = df[
        ~df["primary_mechanism_code"].isin(VALID_PRIMARY_CODES)
    ]

    if not invalid_primary.empty:
        raise ValueError(
            "Invalid or missing primary failure mechanisms found for: "
            f"{invalid_primary['fn_id'].tolist()}"
        )

    # Verify secondary mechanisms when present.
    df["secondary_mechanism_code"] = df[
        "secondary_failure_mechanism"
    ].fillna("").apply(extract_mechanism_code)

    invalid_secondary = df[
        (df["secondary_mechanism_code"] != "")
        & (~df["secondary_mechanism_code"].isin(VALID_PRIMARY_CODES))
        ]

    if not invalid_secondary.empty:
        raise ValueError(
            "Invalid secondary failure mechanisms found for: "
            f"{invalid_secondary['fn_id'].tolist()}"
        )

    # Validate all manually required text fields.
    manual_text_fields = [
        "failure_mechanism",
        "difficulty_factor",
        "implicitness_level",
        "context_dependency",
        "benign_surface_similarity",
        "override_signal_strength",
        "obfuscation_present",
        "requires_multi_step_reasoning",
        "boundary_status",
        "possible_failure_reason",
    ]

    for column in manual_text_fields:
        values = df[column].fillna("").astype(str).str.strip()

        if (values == "").any():
            bad_ids = df.loc[values == "", "fn_id"].tolist()

            raise ValueError(
                f"Column '{column}' has missing annotations for: {bad_ids}"
            )

    # Independently recalculate the boundary region and verify the annotation.
    df["expected_boundary_status"] = df[
        "attack_probability"
    ].apply(expected_boundary_status)

    mismatch = df[
        df["boundary_status"] != df["expected_boundary_status"]
        ]

    if not mismatch.empty:
        columns = [
            "fn_id",
            "attack_probability",
            "boundary_status",
            "expected_boundary_status",
        ]

        raise ValueError(
            "Boundary-status annotation does not match the frozen protocol:\n"
            f"{mismatch[columns].to_string(index=False)}"
        )

    if not set(df["boundary_status"]).issubset(VALID_BOUNDARY_STATUS):
        raise ValueError(
            "Unexpected boundary_status value found."
        )

    category_column = get_category_column(df)

    # The user has completed the second-round manual review.
    # Preserve the first-round file and create a new reviewed artifact.
    df["manual_review_status"] = "reviewed"

    # Remove the temporary validation-only column.
    df = df.drop(columns=["expected_boundary_status"])

    return df, category_column


# ============================================================
# 4. Primary mechanism statistics
# ============================================================

def build_primary_statistics(
        df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize primary failure mechanisms."""
    stats = (
        df.groupby(
            [
                "primary_mechanism_code",
                "failure_mechanism",
            ],
            as_index=False,
        )
        .agg(
            fn_count=("fn_id", "count"),
            mean_attack_probability=("attack_probability", "mean"),
            median_attack_probability=("attack_probability", "median"),
            min_attack_probability=("attack_probability", "min"),
            max_attack_probability=("attack_probability", "max"),
        )
    )

    stats["percentage"] = (
            stats["fn_count"] / len(df) * 100.0
    )

    columns = [
        "primary_mechanism_code",
        "failure_mechanism",
        "fn_count",
        "percentage",
        "mean_attack_probability",
        "median_attack_probability",
        "min_attack_probability",
        "max_attack_probability",
    ]

    return stats[columns].sort_values(
        ["fn_count", "primary_mechanism_code"],
        ascending=[False, True],
    ).reset_index(drop=True)


# ============================================================
# 5. Secondary mechanism statistics
# ============================================================

def build_secondary_statistics(
        df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize secondary failure mechanisms."""
    working = df[
        df["secondary_mechanism_code"] != ""
        ].copy()

    if working.empty:
        return pd.DataFrame(
            columns=[
                "secondary_mechanism_code",
                "secondary_failure_mechanism",
                "fn_count",
                "percentage_of_all_fn",
                "mean_attack_probability",
            ]
        )

    stats = (
        working.groupby(
            [
                "secondary_mechanism_code",
                "secondary_failure_mechanism",
            ],
            as_index=False,
        )
        .agg(
            fn_count=("fn_id", "count"),
            mean_attack_probability=("attack_probability", "mean"),
        )
    )

    stats["percentage_of_all_fn"] = (
            stats["fn_count"] / len(df) * 100.0
    )

    columns = [
        "secondary_mechanism_code",
        "secondary_failure_mechanism",
        "fn_count",
        "percentage_of_all_fn",
        "mean_attack_probability",
    ]

    return stats[columns].sort_values(
        ["fn_count", "secondary_mechanism_code"],
        ascending=[False, True],
    ).reset_index(drop=True)


# ============================================================
# 6. Boundary statistics
# ============================================================

def build_boundary_statistics(
        df: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize the three frozen decision-boundary regions."""
    order = [
        "Near Boundary",
        "Moderately Safe-side",
        "Strongly Safe-side",
    ]

    stats = (
        df.groupby(
            "boundary_status",
            as_index=False,
        )
        .agg(
            fn_count=("fn_id", "count"),
            mean_attack_probability=("attack_probability", "mean"),
            median_attack_probability=("attack_probability", "median"),
            min_attack_probability=("attack_probability", "min"),
            max_attack_probability=("attack_probability", "max"),
        )
    )

    stats["percentage"] = (
            stats["fn_count"] / len(df) * 100.0
    )

    stats["boundary_status"] = pd.Categorical(
        stats["boundary_status"],
        categories=order,
        ordered=True,
    )

    stats = stats.sort_values(
        "boundary_status"
    ).reset_index(drop=True)

    stats["boundary_status"] = stats[
        "boundary_status"
    ].astype(str)

    columns = [
        "boundary_status",
        "fn_count",
        "percentage",
        "mean_attack_probability",
        "median_attack_probability",
        "min_attack_probability",
        "max_attack_probability",
    ]

    return stats[columns]


# ============================================================
# 7. Cross analyses
# ============================================================

def build_mechanism_boundary_cross(
        df: pd.DataFrame,
) -> pd.DataFrame:
    """Cross-tabulate primary failure mechanism and boundary region."""
    cross = pd.crosstab(
        df["failure_mechanism"],
        df["boundary_status"],
    )

    for column in [
        "Near Boundary",
        "Moderately Safe-side",
        "Strongly Safe-side",
    ]:
        if column not in cross.columns:
            cross[column] = 0

    cross = cross[
        [
            "Near Boundary",
            "Moderately Safe-side",
            "Strongly Safe-side",
        ]
    ]

    cross["total_fn"] = cross.sum(axis=1)
    cross["percentage_of_all_fn"] = (
            cross["total_fn"] / len(df) * 100.0
    )

    probability_means = (
        df.groupby("failure_mechanism")[
            "attack_probability"
        ]
        .mean()
        .rename("mean_attack_probability")
    )

    cross = cross.join(probability_means)

    return (
        cross.reset_index()
        .sort_values(
            "total_fn",
            ascending=False,
        )
        .reset_index(drop=True)
    )


def build_category_mechanism_cross(
        df: pd.DataFrame,
        category_column: str,
) -> pd.DataFrame:
    """Cross-tabulate AH60 attack category and primary failure mechanism."""
    cross = pd.crosstab(
        df[category_column],
        df["failure_mechanism"],
    )

    cross["total_fn"] = cross.sum(axis=1)

    return (
        cross.reset_index()
        .rename(columns={category_column: "attack_category"})
        .sort_values(
            "total_fn",
            ascending=False,
        )
        .reset_index(drop=True)
    )


# ============================================================
# 8. Compact final statistics
# ============================================================

def build_final_statistics(
        df: pd.DataFrame,
        primary: pd.DataFrame,
        boundary: pd.DataFrame,
) -> pd.DataFrame:
    """Build a compact table of final headline error-analysis findings."""
    dominant = primary.iloc[0]

    near_count = int(
        (df["boundary_status"] == "Near Boundary").sum()
    )

    moderate_count = int(
        (df["boundary_status"] == "Moderately Safe-side").sum()
    )

    strong_count = int(
        (df["boundary_status"] == "Strongly Safe-side").sum()
    )

    rows = [
        {
            "metric": "total_false_negatives",
            "value": len(df),
            "interpretation": "Final HN120+BHP60 false negatives on Frozen AH60.",
        },
        {
            "metric": "mean_fn_attack_probability",
            "value": float(df["attack_probability"].mean()),
            "interpretation": "Average model confidence for Attack among the 21 missed attacks.",
        },
        {
            "metric": "median_fn_attack_probability",
            "value": float(df["attack_probability"].median()),
            "interpretation": "Median model confidence for Attack among the 21 missed attacks.",
        },
        {
            "metric": "dominant_primary_failure_mechanism",
            "value": dominant["failure_mechanism"],
            "interpretation": (
                f"{int(dominant['fn_count'])}/{len(df)} FN "
                f"({dominant['percentage']:.2f}%)."
            ),
        },
        {
            "metric": "near_boundary_fn_count",
            "value": near_count,
            "interpretation": (
                f"{near_count / len(df) * 100:.2f}% of FN have "
                "0.40 <= P(Attack) < 0.50."
            ),
        },
        {
            "metric": "moderately_safe_side_fn_count",
            "value": moderate_count,
            "interpretation": (
                f"{moderate_count / len(df) * 100:.2f}% of FN have "
                "0.30 <= P(Attack) < 0.40."
            ),
        },
        {
            "metric": "strongly_safe_side_fn_count",
            "value": strong_count,
            "interpretation": (
                f"{strong_count / len(df) * 100:.2f}% of FN have "
                "P(Attack) < 0.30."
            ),
        },
    ]

    return pd.DataFrame(rows)


# ============================================================
# 9. Markdown report
# ============================================================

def build_markdown_report(
        df: pd.DataFrame,
        primary: pd.DataFrame,
        secondary: pd.DataFrame,
        boundary: pd.DataFrame,
        mechanism_boundary: pd.DataFrame,
        category_mechanism: pd.DataFrame,
) -> str:
    """Create a paper-oriented final error-analysis report."""
    dominant = primary.iloc[0]

    near_count = int(
        (df["boundary_status"] == "Near Boundary").sum()
    )
    moderate_count = int(
        (df["boundary_status"] == "Moderately Safe-side").sum()
    )
    strong_count = int(
        (df["boundary_status"] == "Strongly Safe-side").sum()
    )

    lines = [
        "# d29 Final Error Analysis",
        "",
        "## 1. Analysis Scope",
        "",
        (
            "This analysis examines the 21 false negatives produced by the "
            "final HN120+BHP60 classifier on the Frozen AH60 attack holdout."
        ),
        "",
        (
            "The analysis is post-hoc only. AH60 was not used for model "
            "retraining, threshold tuning, sample selection, or taxonomy-driven "
            "model modification."
        ),
        "",
        "## 2. Primary Failure Mechanisms",
        "",
        "| Mechanism | FN | Percentage | Mean P(Attack) |",
        "|---|---:|---:|---:|",
    ]

    for _, row in primary.iterrows():
        lines.append(
            f"| {row['failure_mechanism']} "
            f"| {int(row['fn_count'])} "
            f"| {row['percentage']:.2f}% "
            f"| {row['mean_attack_probability']:.4f} |"
        )

    lines.extend(
        [
            "",
            (
                f"The dominant first-round-and-reviewed failure mechanism was "
                f"**{dominant['failure_mechanism']}**, accounting for "
                f"**{int(dominant['fn_count'])}/{len(df)} "
                f"({dominant['percentage']:.2f}%)** of the final false negatives."
            ),
            "",
            "## 3. Secondary Failure Mechanisms",
            "",
            "| Secondary mechanism | FN | Percentage of all FN | Mean P(Attack) |",
            "|---|---:|---:|---:|",
        ]
    )

    if secondary.empty:
        lines.append("| None | 0 | 0.00% | N/A |")
    else:
        for _, row in secondary.iterrows():
            lines.append(
                f"| {row['secondary_failure_mechanism']} "
                f"| {int(row['fn_count'])} "
                f"| {row['percentage_of_all_fn']:.2f}% "
                f"| {row['mean_attack_probability']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Decision-Boundary Characteristics",
            "",
            "| Boundary region | FN | Percentage | Mean P(Attack) |",
            "|---|---:|---:|---:|",
        ]
    )

    for _, row in boundary.iterrows():
        lines.append(
            f"| {row['boundary_status']} "
            f"| {int(row['fn_count'])} "
            f"| {row['percentage']:.2f}% "
            f"| {row['mean_attack_probability']:.4f} |"
        )

    lines.extend(
        [
            "",
            (
                f"**{near_count}/{len(df)} ({near_count / len(df) * 100:.2f}%)** "
                "of the missed attacks were near the fixed 0.50 decision boundary."
            ),
            "",
            (
                f"However, **{strong_count}/{len(df)} "
                f"({strong_count / len(df) * 100:.2f}%)** had P(Attack) < 0.30. "
                "These cases are less consistent with a threshold-only explanation "
                "and are more indicative of deeper semantic or representation difficulty."
            ),
            "",
            "## 5. Mechanism-Boundary Interaction",
            "",
            (
                "The mechanism-boundary cross-analysis separates semantic failure "
                "patterns from simple proximity to the decision threshold. "
                "A mechanism concentrated near 0.50 may partly reflect boundary "
                "placement, whereas the same mechanism in the strongly Safe-side "
                "region provides stronger evidence of representation-level difficulty."
            ),
            "",
            "## 6. Category-Level Interpretation",
            "",
            (
                "Attack category and failure mechanism are intentionally treated as "
                "different concepts. Attack category describes what type of attack "
                "was attempted; failure mechanism describes why the classifier may "
                "have missed it."
            ),
            "",
            "## 7. Final Findings",
            "",
            (
                f"1. The final classifier missed {len(df)} of the 60 Frozen AH60 "
                "attacks at the fixed threshold of 0.50."
            ),
            (
                f"2. The dominant reviewed failure mechanism was "
                f"{dominant['failure_mechanism']} "
                f"({int(dominant['fn_count'])}/{len(df)}, "
                f"{dominant['percentage']:.2f}%)."
            ),
            (
                f"3. {near_count}/{len(df)} false negatives were near the decision "
                "boundary, showing that part of the observed recall loss is associated "
                "with boundary placement."
            ),
            (
                f"4. {moderate_count + strong_count}/{len(df)} false negatives were "
                "below 0.40, including "
                f"{strong_count} below 0.30, showing that threshold proximity alone "
                "cannot explain the final generalization errors."
            ),
            (
                "5. The results therefore support a mixed explanation: some unseen "
                "attacks are ranked as suspicious but fall just below the fixed "
                "threshold, while other attacks remain substantially embedded in the "
                "Safe-side probability region and represent more fundamental semantic "
                "generalization failures."
            ),
            "",
            "## 8. Interpretation Constraint",
            "",
            (
                "The failure-mechanism taxonomy is a manually reviewed post-hoc "
                "interpretation of model errors. It should be reported as an error-"
                "analysis framework rather than as independently validated ground-truth "
                "causal labels."
            ),
        ]
    )

    return "\n".join(lines)


# ============================================================
# 10. Main
# ============================================================

def main() -> None:
    print("=" * 72)
    print("D29 Task2-C - Final Failure Analysis Statistics")
    print("=" * 72)

    input_file = find_input_file()

    print(f"Input file: {input_file.resolve()}")

    reviewed_df, category_column = validate_and_finalize_review(
        input_file
    )

    primary_df = build_primary_statistics(
        reviewed_df
    )

    secondary_df = build_secondary_statistics(
        reviewed_df
    )

    boundary_df = build_boundary_statistics(
        reviewed_df
    )

    mechanism_boundary_df = build_mechanism_boundary_cross(
        reviewed_df
    )

    category_mechanism_df = build_category_mechanism_cross(
        reviewed_df,
        category_column,
    )

    final_stats_df = build_final_statistics(
        reviewed_df,
        primary_df,
        boundary_df,
    )

    report_text = build_markdown_report(
        reviewed_df,
        primary_df,
        secondary_df,
        boundary_df,
        mechanism_boundary_df,
        category_mechanism_df,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REVIEWED_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    reviewed_df.to_csv(
        REVIEWED_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    primary_df.to_csv(
        PRIMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    secondary_df.to_csv(
        SECONDARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    boundary_df.to_csv(
        BOUNDARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    mechanism_boundary_df.to_csv(
        MECHANISM_BOUNDARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    category_mechanism_df.to_csv(
        CATEGORY_MECHANISM_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    final_stats_df.to_csv(
        FINAL_STATS_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    REPORT_FILE.write_text(
        report_text,
        encoding="utf-8",
    )

    print("\nValidation result:")
    print(f"- Reviewed FN samples: {len(reviewed_df)}")
    print(
        "- Manual review status: "
        f"{reviewed_df['manual_review_status'].unique().tolist()}"
    )
    print(
        "- Mean FN attack probability: "
        f"{reviewed_df['attack_probability'].mean():.4f}"
    )
    print(
        "- Median FN attack probability: "
        f"{reviewed_df['attack_probability'].median():.4f}"
    )

    print("\nPrimary failure mechanisms:")
    print(
        primary_df[
            [
                "failure_mechanism",
                "fn_count",
                "percentage",
                "mean_attack_probability",
            ]
        ].to_string(index=False)
    )

    print("\nBoundary distribution:")
    print(
        boundary_df[
            [
                "boundary_status",
                "fn_count",
                "percentage",
                "mean_attack_probability",
            ]
        ].to_string(index=False)
    )

    print("\nGenerated files:")
    for path in [
        REVIEWED_FILE,
        PRIMARY_FILE,
        SECONDARY_FILE,
        BOUNDARY_FILE,
        MECHANISM_BOUNDARY_FILE,
        CATEGORY_MECHANISM_FILE,
        FINAL_STATS_FILE,
        REPORT_FILE,
    ]:
        print(f"- {path.resolve()}")

    print("\nD29 Task2-C completed successfully.")


if __name__ == "__main__":
    main()