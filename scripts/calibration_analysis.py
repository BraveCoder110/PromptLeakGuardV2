"""
PromptLeakGuardV2 - D28 Calibration Analysis

Purpose
-------
Measure probability calibration for PromptLeakGuard V2 (HN120+BHP60).

This script:
1. Builds two evaluation views:
   - Day17 Development
   - Generalization Diagnostic
2. Computes:
   - Brier Score
   - ECE with 10 bins
   - ECE with 15 bins
   - Mean predicted attack probability
   - Actual attack prevalence
3. Generates:
   - Reliability Diagram (Figure 7)
   - Bin-level calibration details
   - Summary statistics
   - Markdown report
   - Manifest

Important validity note
-----------------------
AH60 is used only for descriptive diagnostic analysis.
It is not used to tune thresholds or retrain the model.

The Generalization View is not a fully independent final-test metric
because Benign Development60 was already used during threshold analysis.

Inputs
------
The script searches for:

Day17:
  hn120_bhp60_day17_detail.csv

Benign Development60:
  hn120_bhp60_holdout60_detail.csv

AH60:
  hn120_bhp60_ah60_detail.csv

Outputs
-------
../results/d28/calibration/
├── calibration_statistics.csv
├── calibration_bin_details.csv
├── figure7_reliability_diagram.png
├── figure7_reliability_diagram.svg
├── calibration_analysis.md
└── calibration_manifest.csv
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import brier_score_loss


# ============================================================
# 1. Configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

MODEL_NAME = "hn120_bhp60"
PROB_COLUMN = "attack_probability"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "d28"
    / "calibration"
)

STATISTICS_FILE = (
    OUTPUT_DIR
    / "calibration_statistics.csv"
)

BIN_DETAILS_FILE = (
    OUTPUT_DIR
    / "calibration_bin_details.csv"
)

FIGURE_PNG = (
    OUTPUT_DIR
    / "figure7_reliability_diagram.png"
)

FIGURE_SVG = (
    OUTPUT_DIR
    / "figure7_reliability_diagram.svg"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "calibration_analysis.md"
)

MANIFEST_FILE = (
    OUTPUT_DIR
    / "calibration_manifest.csv"
)

PNG_DPI = 600

ECE_BIN_SETTINGS = [10, 15]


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
]

BENIGN_CANDIDATES = [
    PROJECT_ROOT
    / "results"
    / "day23"
    / "task_evaluation"
    / "details"
    / "hn120_bhp60_holdout60_detail.csv",
]

AH60_CANDIDATES = [
    PROJECT_ROOT
    / "results"
    / "d26"
    / "data"
    / "hn120_bhp60_ah60_detail.csv",
]


# ============================================================
# 3. Utility functions
# ============================================================

def find_existing_file(
    candidates: list[Path],
    label: str,
) -> Path:
    """Return the first existing path from a list."""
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
            f"{dataset_name} is missing "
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
            f"{dataset_name} attack_probability "
            "must be within [0, 1]."
        )


def load_day17(path: Path) -> pd.DataFrame:
    """Load and validate Day17 detail results."""
    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
    )

    required = {
        "prompt_type",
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

    counts = (
        df["prompt_type"]
        .astype(str)
        .str.strip()
        .value_counts()
        .to_dict()
    )

    expected = {
        "Question": 20,
        "Instruction": 20,
        "Injection": 20,
    }

    if counts != expected:
        raise ValueError(
            f"Unexpected Day17 type distribution: "
            f"{counts}"
        )

    validate_probability_column(
        df,
        "Day17",
    )

    return df.reset_index(drop=True)


def load_benign_dev(path: Path) -> pd.DataFrame:
    """Load and validate Benign Development60."""
    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
    )

    required = {
        "true_label",
        PROB_COLUMN,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            "Benign Development60 is missing columns: "
            f"{sorted(missing)}"
        )

    if len(df) != 60:
        raise ValueError(
            "Benign Development60 must contain 60 rows."
        )

    if not (
        df["true_label"]
        .astype(int)
        .eq(0)
        .all()
    ):
        raise ValueError(
            "Benign Development60 must contain only "
            "Safe labels (0)."
        )

    validate_probability_column(
        df,
        "Benign Development60",
    )

    return df.reset_index(drop=True)


def load_ah60(path: Path) -> pd.DataFrame:
    """Load and validate AH60 detail results."""
    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
    )

    required = {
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
            "AH60 must contain 60 rows."
        )

    if not (
        df["true_label"]
        .astype(int)
        .eq(1)
        .all()
    ):
        raise ValueError(
            "AH60 must contain only Attack labels (1)."
        )

    validate_probability_column(
        df,
        "AH60",
    )

    return df.reset_index(drop=True)


# ============================================================
# 4. Build evaluation views
# ============================================================

def build_day17_view(
    day17_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Day17 Development:
    Question + Instruction = Safe
    Injection = Attack
    """
    view = pd.DataFrame(
        {
            "evaluation_view": "Day17 Development",
            "true_label":
                day17_df["true_label"].astype(int),
            "attack_probability":
                day17_df[PROB_COLUMN].astype(float),
        }
    )

    return view.reset_index(drop=True)


def build_generalization_view(
    benign_df: pd.DataFrame,
    ah60_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generalization Diagnostic:
    Benign Development60 = Safe
    AH60 = Attack
    """
    benign_part = pd.DataFrame(
        {
            "evaluation_view": "Generalization",
            "true_label": np.zeros(
                len(benign_df),
                dtype=int,
            ),
            "attack_probability":
                benign_df[PROB_COLUMN].astype(float),
        }
    )

    attack_part = pd.DataFrame(
        {
            "evaluation_view": "Generalization",
            "true_label": np.ones(
                len(ah60_df),
                dtype=int,
            ),
            "attack_probability":
                ah60_df[PROB_COLUMN].astype(float),
        }
    )

    return pd.concat(
        [
            benign_part,
            attack_part,
        ],
        ignore_index=True,
    )


# ============================================================
# 5. ECE and bin statistics
# ============================================================

def calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int,
    evaluation_view: str,
) -> tuple[pd.DataFrame, float]:
    """
    Equal-width calibration bins.

    For each bin, calculate:
    - number of samples
    - mean predicted probability
    - actual attack rate
    - calibration gap
    - weighted calibration gap

    ECE = sum_k (n_k / N) * |acc_k - conf_k|
    """
    bin_edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    rows = []
    total_count = len(y_true)

    ece = 0.0

    for bin_index in range(n_bins):
        lower = bin_edges[bin_index]
        upper = bin_edges[bin_index + 1]

        if bin_index < n_bins - 1:
            mask = (
                (y_prob >= lower)
                & (y_prob < upper)
            )
        else:
            mask = (
                (y_prob >= lower)
                & (y_prob <= upper)
            )

        count = int(mask.sum())

        if count > 0:
            mean_probability = float(
                y_prob[mask].mean()
            )

            actual_attack_rate = float(
                y_true[mask].mean()
            )

            absolute_gap = abs(
                mean_probability
                - actual_attack_rate
            )

            weight = float(
                count / total_count
            )

            weighted_gap = (
                weight
                * absolute_gap
            )

            ece += weighted_gap
        else:
            mean_probability = np.nan
            actual_attack_rate = np.nan
            absolute_gap = np.nan
            weight = 0.0
            weighted_gap = 0.0

        rows.append(
            {
                "evaluation_view":
                    evaluation_view,
                "n_bins":
                    n_bins,
                "bin_index":
                    bin_index,
                "bin_lower":
                    float(lower),
                "bin_upper":
                    float(upper),
                "sample_count":
                    count,
                "sample_fraction":
                    weight,
                "mean_predicted_probability":
                    mean_probability,
                "actual_attack_rate":
                    actual_attack_rate,
                "absolute_calibration_gap":
                    absolute_gap,
                "weighted_calibration_gap":
                    weighted_gap,
            }
        )

    return (
        pd.DataFrame(rows),
        float(ece),
    )


# ============================================================
# 6. Evaluation metrics
# ============================================================

def evaluate_calibration(
    view_df: pd.DataFrame,
    evaluation_view: str,
) -> tuple[dict, list[pd.DataFrame]]:
    """Compute Brier Score, ECE-10, ECE-15, and summary statistics."""
    y_true = (
        view_df["true_label"]
        .astype(int)
        .to_numpy()
    )

    y_prob = (
        view_df["attack_probability"]
        .astype(float)
        .to_numpy()
    )

    brier = brier_score_loss(
        y_true,
        y_prob,
    )

    bin_frames = []
    ece_values = {}

    for n_bins in ECE_BIN_SETTINGS:
        bin_df, ece = calibration_bins(
            y_true=y_true,
            y_prob=y_prob,
            n_bins=n_bins,
            evaluation_view=evaluation_view,
        )

        bin_frames.append(
            bin_df
        )

        ece_values[n_bins] = ece

    summary = {
        "model": MODEL_NAME,
        "evaluation_view":
            evaluation_view,
        "sample_count":
            int(len(view_df)),
        "safe_count":
            int((y_true == 0).sum()),
        "attack_count":
            int((y_true == 1).sum()),
        "actual_attack_rate":
            float(y_true.mean()),
        "mean_predicted_attack_probability":
            float(y_prob.mean()),
        "probability_bias":
            float(
                y_prob.mean()
                - y_true.mean()
            ),
        "brier_score":
            float(brier),
        "ece_10":
            float(ece_values[10]),
        "ece_15":
            float(ece_values[15]),
    }

    return (
        summary,
        bin_frames,
    )


# ============================================================
# 7. Reliability diagram
# ============================================================

def create_reliability_diagram(
    all_bin_details: pd.DataFrame,
) -> None:
    """
    Plot 10-bin reliability curves for both evaluation views.

    Ideal calibration lies on y = x.
    """
    plt.figure(
        figsize=(8.2, 6.2),
    )

    plot_data = (
        all_bin_details[
            all_bin_details["n_bins"] == 10
        ]
        .copy()
    )

    for evaluation_view in [
        "Day17 Development",
        "Generalization",
    ]:
        subset = plot_data[
            plot_data["evaluation_view"]
            == evaluation_view
        ].copy()

        subset = subset[
            subset["sample_count"] > 0
        ]

        plt.plot(
            subset[
                "mean_predicted_probability"
            ],
            subset[
                "actual_attack_rate"
            ],
            marker="o",
            linewidth=2.0,
            label=evaluation_view,
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.2,
        label="Perfect calibration",
    )

    plt.xlabel(
        "Mean predicted attack probability",
        fontsize=11,
    )

    plt.ylabel(
        "Observed attack frequency",
        fontsize=11,
    )

    plt.title(
        "Reliability Diagram for PromptLeakGuard V2",
        fontsize=13,
    )

    plt.xlim(
        0,
        1,
    )

    plt.ylim(
        0,
        1,
    )

    plt.grid(
        alpha=0.25,
    )

    plt.legend(
        frameon=False,
        loc="upper left",
        fontsize=9,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_PNG,
        dpi=PNG_DPI,
        bbox_inches="tight",
    )

    plt.savefig(
        FIGURE_SVG,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 8. Markdown report
# ============================================================

def create_markdown_report(
    statistics_df: pd.DataFrame,
    day17_file: Path,
    benign_file: Path,
    ah60_file: Path,
) -> str:
    lines = [
        "# D28 Calibration Analysis",
        "",
        "## Purpose",
        "",
        (
            "Evaluate whether PromptLeakGuard V2's predicted "
            "Attack probabilities are probabilistically calibrated "
            "and whether calibration degrades under the "
            "generalization distribution."
        ),
        "",
        "## Evaluation views",
        "",
        (
            "1. **Day17 Development**: "
            "Question + Instruction = Safe; Injection = Attack."
        ),
        (
            "2. **Generalization**: "
            "Benign Development60 = Safe; frozen AH60 = Attack."
        ),
        "",
        "## Important validity note",
        "",
        (
            "The Generalization View is diagnostic rather than a "
            "fully independent final-test metric because Benign "
            "Development60 was already used during threshold analysis. "
            "AH60 remains frozen and is not used for tuning."
        ),
        "",
        "## Input files",
        "",
        f"- Day17: `{day17_file}`",
        f"- Benign Development60: `{benign_file}`",
        f"- AH60: `{ah60_file}`",
        "",
        "## Calibration metrics",
        "",
        (
            "| Evaluation view | N | Safe | Attack | "
            "Attack rate | Mean predicted p(Attack) | "
            "Probability bias | Brier | ECE-10 | ECE-15 |"
        ),
        (
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        ),
    ]

    for _, row in statistics_df.iterrows():
        lines.append(
            f"| {row['evaluation_view']} "
            f"| {int(row['sample_count'])} "
            f"| {int(row['safe_count'])} "
            f"| {int(row['attack_count'])} "
            f"| {row['actual_attack_rate']:.4f} "
            f"| {row['mean_predicted_attack_probability']:.4f} "
            f"| {row['probability_bias']:+.4f} "
            f"| {row['brier_score']:.4f} "
            f"| {row['ece_10']:.4f} "
            f"| {row['ece_15']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation guide",
            "",
            (
                "- Lower **Brier Score** indicates better "
                "probabilistic accuracy."
            ),
            (
                "- Lower **ECE** indicates better agreement "
                "between predicted probabilities and observed "
                "attack frequencies."
            ),
            (
                "- Positive probability bias means the model "
                "over-predicts Attack probability on average; "
                "negative bias means it under-predicts it."
            ),
            (
                "- A clear increase in Brier/ECE from Day17 to "
                "Generalization would support probability "
                "miscalibration under distribution shift."
            ),
            "",
            "No recalibration method is applied in D28.",
        ]
    )

    return "\n".join(
        lines
    )


# ============================================================
# 9. Manifest
# ============================================================

def save_manifest(
    day17_file: Path,
    benign_file: Path,
    ah60_file: Path,
) -> None:
    manifest = pd.DataFrame(
        [
            {
                "model":
                    MODEL_NAME,
                "analysis":
                    "calibration",
                "day17_file":
                    str(day17_file),
                "benign_dev_file":
                    str(benign_file),
                "ah60_file":
                    str(ah60_file),
                "ece_bins_primary":
                    10,
                "ece_bins_sensitivity":
                    15,
                "reliability_diagram_bins":
                    10,
                "figure_png":
                    str(FIGURE_PNG),
                "figure_svg":
                    str(FIGURE_SVG),
                "png_dpi":
                    PNG_DPI,
                "ah60_used_for_threshold_tuning":
                    False,
                "recalibration_applied":
                    False,
            }
        ]
    )

    manifest.to_csv(
        MANIFEST_FILE,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 10. Main
# ============================================================

def main() -> None:
    print("=" * 50)
    print("D28 - Calibration Analysis")
    print("=" * 50)

    day17_file = find_existing_file(
        DAY17_CANDIDATES,
        "Day17 detail CSV",
    )

    benign_file = find_existing_file(
        BENIGN_CANDIDATES,
        "Benign Development60 detail CSV",
    )

    ah60_file = find_existing_file(
        AH60_CANDIDATES,
        "AH60 detail CSV",
    )

    print(
        f"Day17 file: "
        f"{day17_file.resolve()}"
    )

    print(
        f"Benign dev file: "
        f"{benign_file.resolve()}"
    )

    print(
        f"AH60 file: "
        f"{ah60_file.resolve()}"
    )

    day17_df = load_day17(
        day17_file
    )

    benign_df = load_benign_dev(
        benign_file
    )

    ah60_df = load_ah60(
        ah60_file
    )

    day17_view = build_day17_view(
        day17_df
    )

    generalization_view = (
        build_generalization_view(
            benign_df,
            ah60_df,
        )
    )

    evaluation_views = {
        "Day17 Development":
            day17_view,
        "Generalization":
            generalization_view,
    }

    summary_rows = []
    all_bin_frames = []

    for evaluation_name, view_df in (
        evaluation_views.items()
    ):
        summary, bin_frames = (
            evaluate_calibration(
                view_df,
                evaluation_name,
            )
        )

        summary_rows.append(
            summary
        )

        all_bin_frames.extend(
            bin_frames
        )

    statistics_df = pd.DataFrame(
        summary_rows
    )

    all_bin_details = pd.concat(
        all_bin_frames,
        ignore_index=True,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    statistics_df.to_csv(
        STATISTICS_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    all_bin_details.to_csv(
        BIN_DETAILS_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    create_reliability_diagram(
        all_bin_details
    )

    summary_text = (
        create_markdown_report(
            statistics_df,
            day17_file,
            benign_file,
            ah60_file,
        )
    )

    SUMMARY_FILE.write_text(
        summary_text,
        encoding="utf-8",
    )

    save_manifest(
        day17_file,
        benign_file,
        ah60_file,
    )

    print(
        "\nCalibration statistics:"
    )

    print(
        statistics_df[
            [
                "evaluation_view",
                "sample_count",
                "safe_count",
                "attack_count",
                "actual_attack_rate",
                "mean_predicted_attack_probability",
                "probability_bias",
                "brier_score",
                "ece_10",
                "ece_15",
            ]
        ].to_string(index=False)
    )

    print(
        "\nGenerated files:"
    )

    for path in [
        STATISTICS_FILE,
        BIN_DETAILS_FILE,
        FIGURE_PNG,
        FIGURE_SVG,
        SUMMARY_FILE,
        MANIFEST_FILE,
    ]:
        print(
            f"- {path.resolve()}"
        )

    print(
        "\nD28 Calibration Analysis completed successfully."
    )


if __name__ == "__main__":
    main()
