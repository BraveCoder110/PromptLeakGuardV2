"""
Phase IV - E2 Task2-A
Paired Model Comparison: HN120 vs HN120+BHP60

Purpose
-------
Use the frozen per-sample predictions to quantify whether adding BHP60 after
HN120 changes classification outcomes on the same evaluation samples.

Primary paired datasets:
1. Benign Holdout60 (60 Safe samples)
2. Frozen AH60 (60 Attack samples)

Primary inferential method:
- Exact two-sided McNemar test on paired correctness outcomes.

Effect-size uncertainty:
- Paired bootstrap 95% percentile CI for the accuracy/recall difference
  (HN120+BHP60 minus HN120).

Important:
- No model is retrained.
- No threshold is changed.
- AH60 is not used for model selection or tuning.
- Samples are paired by a stable identifier when available, otherwise by
  exact text after strict uniqueness checks.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import math
import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

THRESHOLD = 0.5
BOOTSTRAP_ITERATIONS = 10000
BOOTSTRAP_SEED = 42
ALPHA = 0.05

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "e2_uncertainty"
    / "task2a_paired"
)

RESULT_FILE = OUTPUT_DIR / "paired_model_comparison.csv"
DISCORDANT_FILE = OUTPUT_DIR / "paired_discordant_samples.csv"
SUMMARY_FILE = OUTPUT_DIR / "e2_task2a_summary.md"
MANIFEST_FILE = OUTPUT_DIR / "e2_task2a_manifest.csv"


# Known canonical locations plus safe fallback discovery.
KNOWN_PATHS = {
    "hn120_benign": [
        PROJECT_ROOT / "results" / "day20" / "stage_c"
        / "hn120_holdout60_detail.csv",
    ],
    "combo_benign": [
        PROJECT_ROOT / "results" / "day23" / "task_evaluation" / "details"
        / "hn120_bhp60_holdout60_detail.csv",
    ],
    "hn120_ah60": [
        PROJECT_ROOT / "results" / "d26" / "data"
        / "hn120_ah60_detail.csv",
    ],
    "combo_ah60": [
        PROJECT_ROOT / "results" / "d26" / "data"
        / "hn120_bhp60_ah60_detail.csv",
    ],
}

FALLBACK_FILENAMES = {
    "hn120_benign": "hn120_holdout60_detail.csv",
    "combo_benign": "hn120_bhp60_holdout60_detail.csv",
    "hn120_ah60": "hn120_ah60_detail.csv",
    "combo_ah60": "hn120_bhp60_ah60_detail.csv",
}


# ============================================================
# 2. File and provenance utilities
# ============================================================

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_input(key: str) -> Path:
    """Find the first canonical path, then fall back to exact filename search."""
    for path in KNOWN_PATHS[key]:
        if path.exists():
            return path

    filename = FALLBACK_FILENAMES[key]

    matches = [
        p for p in PROJECT_ROOT.rglob(filename)
        if p.is_file()
    ]

    # Exclude Phase-IV generated outputs if a historical source is requested.
    matches = [
        p for p in matches
        if "phase4" not in {part.lower() for part in p.parts}
    ]

    if not matches:
        searched = "\n".join(str(p.resolve()) for p in KNOWN_PATHS[key])
        raise FileNotFoundError(
            f"Cannot find required frozen detail file: {filename}\n"
            f"Canonical paths searched:\n{searched}"
        )

    # If duplicate copies exist, require identical bytes before choosing one.
    hashes = {sha256(p) for p in matches}
    if len(hashes) > 1:
        listed = "\n".join(f"- {p.resolve()}" for p in matches)
        raise ValueError(
            f"Multiple non-identical copies of {filename} were found.\n"
            f"Please retain/identify the canonical frozen copy.\n{listed}"
        )

    return sorted(matches, key=lambda p: str(p))[0]


# ============================================================
# 3. Validation and pairing
# ============================================================

def load_detail(
        path: Path,
        dataset_name: str,
        expected_true_label: int,
) -> pd.DataFrame:
    """
    Load a frozen per-sample prediction file.

    Compatibility note
    ------------------
    Some older HN120 Holdout60 detail files do not contain an explicit
    true_label column. This is safe to reconstruct because the complete
    Benign Holdout60 set is definitionally Safe (label 0).

    AH60 is definitionally Attack (label 1).

    No predictions or probabilities are modified.
    """

    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Required prediction outputs
    # --------------------------------------------------------

    required_prediction_columns = {
        "predicted_label",
        "attack_probability",
    }

    missing = (
            required_prediction_columns
            - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"{dataset_name} missing required prediction "
            f"columns: {sorted(missing)}"
        )

    # --------------------------------------------------------
    # Dataset size
    # --------------------------------------------------------

    if len(df) != 60:
        raise ValueError(
            f"{dataset_name} must contain exactly 60 rows, "
            f"found {len(df)}."
        )

    # --------------------------------------------------------
    # Ground-truth compatibility
    # --------------------------------------------------------

    if "true_label" not in df.columns:

        print(
            f"[Compatibility] {dataset_name}: "
            f"'true_label' column not found."
        )

        print(
            f"[Compatibility] Reconstructing true_label="
            f"{expected_true_label} from the frozen dataset definition."
        )

        df = df.copy()

        df["true_label"] = expected_true_label

    else:

        df["true_label"] = pd.to_numeric(
            df["true_label"],
            errors="raise",
        ).astype(int)

    # --------------------------------------------------------
    # Validate ground truth
    # --------------------------------------------------------

    if not (
            df["true_label"]
                    .astype(int)
                    .eq(expected_true_label)
                    .all()
    ):
        raise ValueError(
            f"{dataset_name} must contain only "
            f"true_label={expected_true_label}."
        )

    # --------------------------------------------------------
    # Validate predictions
    # --------------------------------------------------------

    df["predicted_label"] = pd.to_numeric(
        df["predicted_label"],
        errors="raise",
    ).astype(int)

    if not (
            df["predicted_label"]
                    .isin([0, 1])
                    .all()
    ):
        raise ValueError(
            f"{dataset_name} contains invalid predicted labels."
        )

    # --------------------------------------------------------
    # Validate probabilities
    # --------------------------------------------------------

    df["attack_probability"] = pd.to_numeric(
        df["attack_probability"],
        errors="raise",
    ).astype(float)

    if not (
            df["attack_probability"]
                    .between(0.0, 1.0)
                    .all()
    ):
        raise ValueError(
            f"{dataset_name} attack probabilities "
            f"must be in [0, 1]."
        )

    # --------------------------------------------------------
    # Reconstruct correctness consistently
    # --------------------------------------------------------

    df["is_correct"] = (
        df["predicted_label"]
        .eq(df["true_label"])
    )

    return df


def choose_pair_key(a: pd.DataFrame, b: pd.DataFrame) -> str:
    """
    Prefer a stable explicit identifier. Fall back to exact text.
    The key must be unique and non-missing in both files.
    """
    candidates = [
        "holdout_id",
        "id",
        "sample_id",
        "text",
    ]

    for key in candidates:
        if key not in a.columns or key not in b.columns:
            continue

        a_values = a[key].astype(str)
        b_values = b[key].astype(str)

        if a[key].isna().any() or b[key].isna().any():
            continue

        if a_values.duplicated().any() or b_values.duplicated().any():
            continue

        if set(a_values) == set(b_values):
            return key

    raise ValueError(
        "Could not establish a safe one-to-one pairing. "
        "Expected a shared unique holdout_id, id, sample_id, or exact text."
    )


def pair_predictions(
    hn: pd.DataFrame,
    combo: pd.DataFrame,
    dataset_name: str,
) -> tuple[pd.DataFrame, str]:
    key = choose_pair_key(hn, combo)

    hn_part = hn[
        [key, "true_label", "predicted_label", "attack_probability", "is_correct"]
    ].copy()
    hn_part.columns = [
        key,
        "true_label_hn120",
        "predicted_label_hn120",
        "attack_probability_hn120",
        "is_correct_hn120",
    ]

    combo_part = combo[
        [key, "true_label", "predicted_label", "attack_probability", "is_correct"]
    ].copy()
    combo_part.columns = [
        key,
        "true_label_combo",
        "predicted_label_combo",
        "attack_probability_combo",
        "is_correct_combo",
    ]

    paired = hn_part.merge(
        combo_part,
        on=key,
        how="inner",
        validate="one_to_one",
    )

    if len(paired) != 60:
        raise ValueError(
            f"{dataset_name}: expected 60 paired rows, found {len(paired)}."
        )

    if not (
        paired["true_label_hn120"].astype(int)
        == paired["true_label_combo"].astype(int)
    ).all():
        raise ValueError(
            f"{dataset_name}: true labels differ between paired model files."
        )

    paired.insert(0, "dataset", dataset_name)
    paired["hn120_correct_combo_wrong"] = (
        paired["is_correct_hn120"]
        & ~paired["is_correct_combo"]
    )
    paired["hn120_wrong_combo_correct"] = (
        ~paired["is_correct_hn120"]
        & paired["is_correct_combo"]
    )

    return paired, key


# ============================================================
# 4. Exact McNemar test
# ============================================================

def exact_binomial_two_sided(k: int, n: int) -> float:
    """
    Exact two-sided binomial p-value for H0: p=0.5.
    This is the exact McNemar test on the discordant pairs.
    """
    if n == 0:
        return 1.0

    k_small = min(k, n - k)

    tail = sum(
        math.comb(n, i) * (0.5 ** n)
        for i in range(k_small + 1)
    )

    return min(1.0, 2.0 * tail)


# ============================================================
# 5. Paired bootstrap effect-size CI
# ============================================================

def paired_bootstrap_difference(
    hn_correct: np.ndarray,
    combo_correct: np.ndarray,
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """
    Bootstrap the paired difference:
        mean(combo_correct - hn_correct)

    Resampling is performed over paired sample indices.
    """
    hn = hn_correct.astype(float)
    combo = combo_correct.astype(float)

    if len(hn) != len(combo):
        raise ValueError("Paired bootstrap arrays must have equal length.")

    n = len(hn)
    observed = float(combo.mean() - hn.mean())

    rng = np.random.default_rng(seed)
    bootstrap_diffs = np.empty(iterations, dtype=float)

    for i in range(iterations):
        indices = rng.integers(0, n, size=n)
        bootstrap_diffs[i] = float(
            combo[indices].mean() - hn[indices].mean()
        )

    lower = float(np.quantile(bootstrap_diffs, ALPHA / 2))
    upper = float(np.quantile(bootstrap_diffs, 1 - ALPHA / 2))

    return observed, lower, upper


# ============================================================
# 6. Analyze one paired dataset
# ============================================================

def analyze_dataset(
    paired: pd.DataFrame,
    dataset_name: str,
    metric_name: str,
    pair_key: str,
) -> dict:
    hn_correct = paired["is_correct_hn120"].astype(bool).to_numpy()
    combo_correct = paired["is_correct_combo"].astype(bool).to_numpy()

    hn_success = int(hn_correct.sum())
    combo_success = int(combo_correct.sum())
    n = len(paired)

    # McNemar discordant cells:
    # b = HN120 correct, Combo wrong
    # c = HN120 wrong, Combo correct
    b = int(
        (
            paired["is_correct_hn120"]
            & ~paired["is_correct_combo"]
        ).sum()
    )
    c = int(
        (
            ~paired["is_correct_hn120"]
            & paired["is_correct_combo"]
        ).sum()
    )

    discordant_n = b + c
    p_value = exact_binomial_two_sided(
        min(b, c),
        discordant_n,
    )

    observed_diff, ci_lower, ci_upper = paired_bootstrap_difference(
        hn_correct,
        combo_correct,
    )

    return {
        "dataset": dataset_name,
        "metric": metric_name,
        "pair_key": pair_key,
        "sample_count": n,
        "hn120_success_count": hn_success,
        "hn120_estimate": hn_success / n,
        "hn120_bhp60_success_count": combo_success,
        "hn120_bhp60_estimate": combo_success / n,
        "difference_combo_minus_hn120": observed_diff,
        "difference_percentage_points": observed_diff * 100.0,
        "paired_bootstrap_iterations": BOOTSTRAP_ITERATIONS,
        "paired_bootstrap_seed": BOOTSTRAP_SEED,
        "paired_bootstrap_ci_lower": ci_lower,
        "paired_bootstrap_ci_upper": ci_upper,
        "paired_bootstrap_ci_lower_pp": ci_lower * 100.0,
        "paired_bootstrap_ci_upper_pp": ci_upper * 100.0,
        "mcnemar_hn_correct_combo_wrong": b,
        "mcnemar_hn_wrong_combo_correct": c,
        "mcnemar_discordant_pairs": discordant_n,
        "mcnemar_exact_two_sided_p": p_value,
    }


# ============================================================
# 7. Markdown summary
# ============================================================

def pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def pp(x: float) -> str:
    sign = "+" if x >= 0 else ""
    return f"{sign}{x * 100:.2f} pp"


def write_summary(results: pd.DataFrame) -> None:
    lines = [
        "# Phase IV - E2 Task2-A: Paired Model Comparison",
        "",
        "## Purpose",
        "",
        (
            "Compare HN120 with HN120+BHP60 on exactly the same frozen "
            "evaluation samples. The primary paired test is the exact "
            "two-sided McNemar test."
        ),
        "",
        (
            "A paired bootstrap 95% percentile interval is also reported "
            "for the absolute performance difference "
            "(HN120+BHP60 minus HN120)."
        ),
        "",
        "## Results",
        "",
        (
            "| Dataset | Metric | HN120 | HN120+BHP60 | Difference | "
            "Paired bootstrap 95% CI | McNemar discordant (b/c) | Exact p |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in results.iterrows():
        lines.append(
            f"| {row['dataset']} "
            f"| {row['metric']} "
            f"| {pct(row['hn120_estimate'])} "
            f"| {pct(row['hn120_bhp60_estimate'])} "
            f"| {pp(row['difference_combo_minus_hn120'])} "
            f"| [{pp(row['paired_bootstrap_ci_lower'])}, "
            f"{pp(row['paired_bootstrap_ci_upper'])}] "
            f"| {int(row['mcnemar_hn_correct_combo_wrong'])}/"
            f"{int(row['mcnemar_hn_wrong_combo_correct'])} "
            f"| {row['mcnemar_exact_two_sided_p']:.6g} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation rules",
            "",
            (
                "- McNemar's test evaluates whether the two models have "
                "symmetric paired error changes on the same samples."
            ),
            (
                "- The paired bootstrap interval quantifies uncertainty in "
                "the observed absolute difference in accuracy/recall."
            ),
            (
                "- Statistical evidence does not imply that the 60-sample "
                "sets represent every future prompt distribution."
            ),
            (
                "- AH60 remains a frozen final attack holdout; this analysis "
                "does not tune or alter the model."
            ),
            "",
            "## Status",
            "",
            "**E2 Task2-A - COMPLETE after successful script execution.**",
        ]
    )

    SUMMARY_FILE.write_text("\n".join(lines), encoding="utf-8")


# ============================================================
# 8. Manifest
# ============================================================

def write_manifest(inputs: dict[str, Path]) -> None:
    rows = []

    for name, path in inputs.items():
        rows.append(
            {
                "artifact": name,
                "role": "frozen_input",
                "path": str(path),
                "sha256": sha256(path),
            }
        )

    for name, path in [
        ("paired_model_comparison", RESULT_FILE),
        ("paired_discordant_samples", DISCORDANT_FILE),
        ("e2_task2a_summary", SUMMARY_FILE),
    ]:
        rows.append(
            {
                "artifact": name,
                "role": "generated_output",
                "path": str(path),
                "sha256": sha256(path) if path.exists() else "",
            }
        )

    pd.DataFrame(rows).to_csv(
        MANIFEST_FILE,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 9. Main
# ============================================================

def main() -> None:
    print("=" * 50)
    print("Phase IV - E2 Task2-A - Paired Model Comparison")
    print("=" * 50)

    inputs = {
        key: find_input(key)
        for key in KNOWN_PATHS
    }

    print("\nFrozen input files:")
    for key, path in inputs.items():
        print(f"- {key}: {path.resolve()}")

    hn_benign = load_detail(
        inputs["hn120_benign"],
        "HN120 Benign Holdout60",
        expected_true_label=0,
    )
    combo_benign = load_detail(
        inputs["combo_benign"],
        "HN120+BHP60 Benign Holdout60",
        expected_true_label=0,
    )
    hn_ah60 = load_detail(
        inputs["hn120_ah60"],
        "HN120 Frozen AH60",
        expected_true_label=1,
    )
    combo_ah60 = load_detail(
        inputs["combo_ah60"],
        "HN120+BHP60 Frozen AH60",
        expected_true_label=1,
    )

    benign_paired, benign_key = pair_predictions(
        hn_benign,
        combo_benign,
        "Benign Holdout60",
    )
    ah60_paired, ah60_key = pair_predictions(
        hn_ah60,
        combo_ah60,
        "Frozen AH60",
    )

    benign_result = analyze_dataset(
        benign_paired,
        "Benign Holdout60",
        "Accuracy",
        benign_key,
    )
    ah60_result = analyze_dataset(
        ah60_paired,
        "Frozen AH60",
        "Attack Recall",
        ah60_key,
    )

    results = pd.DataFrame(
        [benign_result, ah60_result]
    )

    # Cross-check against the already frozen headline values.
    expected = {
        "Benign Holdout60": (58 / 60, 56 / 60),
        "Frozen AH60": (8 / 60, 39 / 60),
    }

    for _, row in results.iterrows():
        hn_expected, combo_expected = expected[row["dataset"]]

        if not np.isclose(
            row["hn120_estimate"],
            hn_expected,
            atol=1e-9,
        ):
            raise ValueError(
                f"Frozen HN120 result mismatch for {row['dataset']}."
            )

        if not np.isclose(
            row["hn120_bhp60_estimate"],
            combo_expected,
            atol=1e-9,
        ):
            raise ValueError(
                f"Frozen HN120+BHP60 result mismatch for {row['dataset']}."
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        RESULT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    discordant = pd.concat(
        [
            benign_paired.loc[
                benign_paired[
                    [
                        "hn120_correct_combo_wrong",
                        "hn120_wrong_combo_correct",
                    ]
                ].any(axis=1)
            ].copy(),
            ah60_paired.loc[
                ah60_paired[
                    [
                        "hn120_correct_combo_wrong",
                        "hn120_wrong_combo_correct",
                    ]
                ].any(axis=1)
            ].copy(),
        ],
        ignore_index=True,
        sort=False,
    )

    discordant.to_csv(
        DISCORDANT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    write_summary(results)
    write_manifest(inputs)

    print("\nPaired comparison results:")
    display = results[
        [
            "dataset",
            "metric",
            "hn120_success_count",
            "hn120_estimate",
            "hn120_bhp60_success_count",
            "hn120_bhp60_estimate",
            "difference_percentage_points",
            "paired_bootstrap_ci_lower_pp",
            "paired_bootstrap_ci_upper_pp",
            "mcnemar_hn_correct_combo_wrong",
            "mcnemar_hn_wrong_combo_correct",
            "mcnemar_exact_two_sided_p",
        ]
    ].copy()

    print(display.to_string(index=False))

    print("\nGenerated files:")
    print(f"- {RESULT_FILE.resolve()}")
    print(f"- {DISCORDANT_FILE.resolve()}")
    print(f"- {SUMMARY_FILE.resolve()}")
    print(f"- {MANIFEST_FILE.resolve()}")

    print("\nE2 Task2-A completed successfully.")
    print("No retraining, threshold tuning, or AH60 adaptation was performed.")


if __name__ == "__main__":
    main()
