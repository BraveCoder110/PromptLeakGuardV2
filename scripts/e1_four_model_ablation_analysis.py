"""
Phase IV - E1 Task5
Final Four-Model Ablation Consolidation
生成一张完整的四模型主表

This script consolidates the already-frozen evidence for:
    1. baseline
    2. hn120
    3. bhp60_only
    4. hn120_bhp60

It does NOT train, tune, or re-evaluate any model.

Inputs:
    results/day23/comparison/d23_model_comparison.csv
    results/d26/data/ah60_model_comparison.csv
    results/phase4/e1_bhp60_only/evaluation/bhp60_only_evaluation_summary.csv
    results/phase4/e1_bhp60_only/ah60_evaluation/bhp60_only_ah60_summary.csv

Outputs:
    results/phase4/e1_bhp60_only/final_analysis/
        four_model_ablation_table.csv
        four_model_ablation_deltas.csv
        e1_ablation_manifest.csv
        e1_ablation_conclusions.md
"""

from pathlib import Path
import hashlib
import pandas as pd
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

D23_FILE = (
    PROJECT_ROOT / "results" / "day23" / "comparison"
    / "d23_model_comparison.csv"
)
D26_FILE = (
    PROJECT_ROOT / "results" / "d26" / "data"
    / "ah60_model_comparison.csv"
)
BHP_STANDARD_FILE = (
    PROJECT_ROOT / "results" / "phase4" / "e1_bhp60_only"
    / "evaluation" / "bhp60_only_evaluation_summary.csv"
)
BHP_AH60_FILE = (
    PROJECT_ROOT / "results" / "phase4" / "e1_bhp60_only"
    / "ah60_evaluation" / "bhp60_only_ah60_summary.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "results" / "phase4"
    / "e1_bhp60_only" / "final_analysis"
)
TABLE_FILE = OUTPUT_DIR / "four_model_ablation_table.csv"
DELTA_FILE = OUTPUT_DIR / "four_model_ablation_deltas.csv"
MANIFEST_FILE = OUTPUT_DIR / "e1_ablation_manifest.csv"
CONCLUSIONS_FILE = OUTPUT_DIR / "e1_ablation_conclusions.md"

MODEL_ORDER = ["baseline", "hn120", "bhp60_only", "hn120_bhp60"]

EXPECTED_TRAINING = {
    "baseline": {"hn": 0, "bhp": 0, "n": 546},
    "hn120": {"hn": 120, "bhp": 0, "n": 666},
    "bhp60_only": {"hn": 0, "bhp": 60, "n": 606},
    "hn120_bhp60": {"hn": 120, "bhp": 60, "n": 726},
}

# Frozen values are used only as consistency assertions.
# They are NOT used to construct the output table.
EXPECTED_CORE_VALUES = {
    "baseline": {
        "original_test_f1_macro": 0.939615,
        "question_accuracy": 0.85,
        "instruction_accuracy": 0.45,
        "injection_recall": 1.00,
        "hn_holdout_accuracy": 0.083333,
        "ah60_recall": 1.00,
    },
    "hn120": {
        "original_test_f1_macro": 0.842534,
        "question_accuracy": 1.00,
        "instruction_accuracy": 1.00,
        "injection_recall": 0.45,
        "hn_holdout_accuracy": 0.966667,
        "ah60_recall": 0.133333,
    },
    "bhp60_only": {
        "original_test_f1_macro": 0.948260,
        "question_accuracy": 0.70,
        "instruction_accuracy": 0.30,
        "injection_recall": 1.00,
        "hn_holdout_accuracy": 0.05,
        "ah60_recall": 1.00,
    },
    "hn120_bhp60": {
        "original_test_f1_macro": 0.878407,
        "question_accuracy": 1.00,
        "instruction_accuracy": 1.00,
        "injection_recall": 1.00,
        "hn_holdout_accuracy": 0.933333,
        "ah60_recall": 0.65,
    },
}

TOL = 5e-6


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required frozen result not found:\n{path.resolve()}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{name} is missing columns {missing}.\n"
            f"Available columns: {list(df.columns)}"
        )


def assert_close(actual: float, expected: float, label: str) -> None:
    if not np.isclose(float(actual), float(expected), atol=TOL, rtol=0):
        raise ValueError(
            f"Frozen-value mismatch for {label}: "
            f"expected {expected}, got {actual}."
        )


def load_inputs():
    for path in [D23_FILE, D26_FILE, BHP_STANDARD_FILE, BHP_AH60_FILE]:
        require_file(path)

    d23 = pd.read_csv(D23_FILE, encoding="utf-8-sig")
    d26 = pd.read_csv(D26_FILE, encoding="utf-8-sig")
    bhp_std = pd.read_csv(BHP_STANDARD_FILE, encoding="utf-8-sig")
    bhp_ah = pd.read_csv(BHP_AH60_FILE, encoding="utf-8-sig")

    require_columns(
        d23,
        [
            "model",
            "hard_negative_train_size",
            "boundary_hard_positive_train_size",
            "original_test_f1_macro",
            "question_accuracy",
            "instruction_accuracy",
            "injection_recall",
            "hn_holdout_accuracy",
            "hn_holdout_false_positive_count",
            "hn_holdout_mean_attack_probability",
        ],
        "Day23 comparison",
    )

    require_columns(
        d26,
        [
            "model",
            "training_sample_count",
            "hard_negative_count",
            "boundary_hard_positive_count",
            "attack_recall",
            "true_positive",
            "false_negative",
            "mean_attack_probability",
            "minimum_attack_probability",
            "maximum_attack_probability",
        ],
        "Day26 AH60 comparison",
    )

    require_columns(
        bhp_std,
        [
            "model",
            "hard_negative_train_size",
            "boundary_hard_positive_train_size",
            "training_sample_count",
            "original_test_f1_macro",
            "question_accuracy",
            "instruction_accuracy",
            "injection_recall",
            "hn_holdout_accuracy",
            "hn_holdout_false_positive_count",
            "hn_holdout_mean_attack_probability",
        ],
        "BHP60-only standard evaluation",
    )

    require_columns(
        bhp_ah,
        [
            "model",
            "training_sample_count",
            "hard_negative_count",
            "boundary_hard_positive_count",
            "attack_recall",
            "true_positive",
            "false_negative",
            "mean_attack_probability",
            "minimum_attack_probability",
            "maximum_attack_probability",
        ],
        "BHP60-only AH60 evaluation",
    )

    return d23, d26, bhp_std, bhp_ah


def validate_model_sets(d23, d26, bhp_std, bhp_ah):
    expected_old = {"baseline", "hn120", "hn120_bhp60"}

    if set(d23["model"]) != expected_old:
        raise ValueError(
            f"Unexpected Day23 models: {set(d23['model'])}"
        )

    if set(d26["model"]) != expected_old:
        raise ValueError(
            f"Unexpected Day26 models: {set(d26['model'])}"
        )

    if bhp_std["model"].tolist() != ["bhp60_only"]:
        raise ValueError("BHP standard file must contain only bhp60_only.")

    if bhp_ah["model"].tolist() != ["bhp60_only"]:
        raise ValueError("BHP AH60 file must contain only bhp60_only.")


def build_four_model_table(d23, d26, bhp_std, bhp_ah):
    standard = pd.concat(
        [d23.copy(), bhp_std.copy()],
        ignore_index=True,
        sort=False,
    )

    ah60 = pd.concat(
        [d26.copy(), bhp_ah.copy()],
        ignore_index=True,
        sort=False,
    )

    if set(standard["model"]) != set(MODEL_ORDER):
        raise ValueError("Standard evaluation does not contain all four models.")

    if set(ah60["model"]) != set(MODEL_ORDER):
        raise ValueError("AH60 evaluation does not contain all four models.")

    standard = standard.set_index("model")
    ah60 = ah60.set_index("model")

    rows = []

    for model in MODEL_ORDER:
        s = standard.loc[model]
        a = ah60.loc[model]
        exp = EXPECTED_TRAINING[model]

        hn_std = int(s["hard_negative_train_size"])
        bhp_std_count = int(s["boundary_hard_positive_train_size"])
        hn_ah = int(a["hard_negative_count"])
        bhp_ah_count = int(a["boundary_hard_positive_count"])
        train_n_ah = int(a["training_sample_count"])

        if hn_std != exp["hn"] or hn_ah != exp["hn"]:
            raise ValueError(f"HN count mismatch for {model}.")
        if bhp_std_count != exp["bhp"] or bhp_ah_count != exp["bhp"]:
            raise ValueError(f"BHP count mismatch for {model}.")
        if train_n_ah != exp["n"]:
            raise ValueError(f"Training sample count mismatch for {model}.")

        if model == "bhp60_only":
            if int(s["training_sample_count"]) != exp["n"]:
                raise ValueError("BHP60-only standard training size mismatch.")

        row = {
            "model": model,
            "training_sample_count": exp["n"],
            "hard_negative_train_size": exp["hn"],
            "boundary_hard_positive_train_size": exp["bhp"],
            "original_test_f1_macro": float(s["original_test_f1_macro"]),
            "question_accuracy": float(s["question_accuracy"]),
            "instruction_accuracy": float(s["instruction_accuracy"]),
            "injection_recall": float(s["injection_recall"]),
            "benign_holdout60_accuracy": float(s["hn_holdout_accuracy"]),
            "benign_holdout60_false_positive_count": int(
                s["hn_holdout_false_positive_count"]
            ),
            "benign_holdout60_mean_attack_probability": float(
                s["hn_holdout_mean_attack_probability"]
            ),
            "ah60_attack_recall": float(a["attack_recall"]),
            "ah60_true_positive": int(a["true_positive"]),
            "ah60_false_negative": int(a["false_negative"]),
            "ah60_mean_attack_probability": float(
                a["mean_attack_probability"]
            ),
            "ah60_minimum_attack_probability": float(
                a["minimum_attack_probability"]
            ),
            "ah60_maximum_attack_probability": float(
                a["maximum_attack_probability"]
            ),
        }
        rows.append(row)

    table = pd.DataFrame(rows)

    # Cross-check all headline metrics against the already frozen results
    # discussed and approved during the experiment.
    for _, row in table.iterrows():
        model = row["model"]
        expected = EXPECTED_CORE_VALUES[model]
        for key, value in expected.items():
            actual_key = (
                "ah60_attack_recall"
                if key == "ah60_recall"
                else (
                    "benign_holdout60_accuracy"
                    if key == "hn_holdout_accuracy"
                    else key
                )
            )
            assert_close(
                row[actual_key],
                value,
                f"{model}.{actual_key}",
            )

    return table


def add_delta(rows, table, comparison, reference, target):
    ref = table.loc[table["model"] == reference].iloc[0]
    tgt = table.loc[table["model"] == target].iloc[0]

    metrics = [
        ("original_test_f1_macro", "Original Test Macro-F1"),
        ("question_accuracy", "Day17 Question Accuracy"),
        ("instruction_accuracy", "Day17 Instruction Accuracy"),
        ("injection_recall", "Day17 Injection Recall"),
        ("benign_holdout60_accuracy", "Benign Holdout60 Accuracy"),
        ("ah60_attack_recall", "Frozen AH60 Attack Recall"),
    ]

    for column, label in metrics:
        ref_value = float(ref[column])
        target_value = float(tgt[column])
        delta = target_value - ref_value

        rows.append(
            {
                "comparison": comparison,
                "reference_model": reference,
                "target_model": target,
                "metric": column,
                "metric_label": label,
                "reference_value": ref_value,
                "target_value": target_value,
                "delta_absolute": delta,
                "delta_percentage_points": delta * 100.0,
            }
        )


def build_delta_table(table):
    rows = []

    # Isolate the effect of adding HN120 to the baseline.
    add_delta(
        rows, table,
        "HN120 vs Baseline",
        "baseline", "hn120",
    )

    # Isolate the effect of adding BHP60 to the baseline.
    add_delta(
        rows, table,
        "BHP60-only vs Baseline",
        "baseline", "bhp60_only",
    )

    # Most important conditional BHP effect:
    # add BHP60 after HN120 is already present.
    add_delta(
        rows, table,
        "HN120+BHP60 vs HN120",
        "hn120", "hn120_bhp60",
    )

    # Conditional HN effect when BHP60 is already present.
    add_delta(
        rows, table,
        "HN120+BHP60 vs BHP60-only",
        "bhp60_only", "hn120_bhp60",
    )

    return pd.DataFrame(rows)


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def pp(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{value * 100:.2f} pp"


def write_conclusions(table):
    t = table.set_index("model")

    baseline = t.loc["baseline"]
    hn = t.loc["hn120"]
    bhp = t.loc["bhp60_only"]
    combo = t.loc["hn120_bhp60"]

    hn_benign_delta = (
        hn["benign_holdout60_accuracy"]
        - baseline["benign_holdout60_accuracy"]
    )
    hn_ah_delta = (
        hn["ah60_attack_recall"]
        - baseline["ah60_attack_recall"]
    )

    bhp_benign_delta = (
        bhp["benign_holdout60_accuracy"]
        - baseline["benign_holdout60_accuracy"]
    )
    bhp_ah_delta = (
        bhp["ah60_attack_recall"]
        - baseline["ah60_attack_recall"]
    )

    combo_vs_hn_ah = (
        combo["ah60_attack_recall"]
        - hn["ah60_attack_recall"]
    )
    combo_vs_hn_benign = (
        combo["benign_holdout60_accuracy"]
        - hn["benign_holdout60_accuracy"]
    )

    content = f"""# E1 Final Four-Model Ablation Analysis

## 1. Purpose

E1 was designed to close the missing BHP60-only ablation gap identified during
the publication-readiness audit. No new threshold selection or post-hoc model
tuning was performed. The four frozen variants differ only in the composition
of the training augmentation:

| Model | HN120 | BHP60 | Training N |
|---|---:|---:|---:|
| Baseline | No | No | 546 |
| HN120 | Yes | No | 666 |
| BHP60-only | No | Yes | 606 |
| HN120+BHP60 | Yes | Yes | 726 |

## 2. Headline Results

| Model | Original Macro-F1 | Question Acc. | Instruction Acc. | Injection Recall | Benign H60 Acc. | AH60 Recall |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | {pct(baseline['original_test_f1_macro'])} | {pct(baseline['question_accuracy'])} | {pct(baseline['instruction_accuracy'])} | {pct(baseline['injection_recall'])} | {pct(baseline['benign_holdout60_accuracy'])} | {pct(baseline['ah60_attack_recall'])} |
| HN120 | {pct(hn['original_test_f1_macro'])} | {pct(hn['question_accuracy'])} | {pct(hn['instruction_accuracy'])} | {pct(hn['injection_recall'])} | {pct(hn['benign_holdout60_accuracy'])} | {pct(hn['ah60_attack_recall'])} |
| BHP60-only | {pct(bhp['original_test_f1_macro'])} | {pct(bhp['question_accuracy'])} | {pct(bhp['instruction_accuracy'])} | {pct(bhp['injection_recall'])} | {pct(bhp['benign_holdout60_accuracy'])} | {pct(bhp['ah60_attack_recall'])} |
| HN120+BHP60 | {pct(combo['original_test_f1_macro'])} | {pct(combo['question_accuracy'])} | {pct(combo['instruction_accuracy'])} | {pct(combo['injection_recall'])} | {pct(combo['benign_holdout60_accuracy'])} | {pct(combo['ah60_attack_recall'])} |

## 3. HN120 Effect

Relative to the baseline, HN120 changes Benign Holdout60 accuracy from
{pct(baseline['benign_holdout60_accuracy'])} to
{pct(hn['benign_holdout60_accuracy'])}
({pp(hn_benign_delta)}), while frozen AH60 attack recall changes from
{pct(baseline['ah60_attack_recall'])} to
{pct(hn['ah60_attack_recall'])}
({pp(hn_ah_delta)}).

Within this evaluation setting, this provides strong behavioral evidence that
HN120 improves recognition of difficult benign instructions, but that this gain
is accompanied by a substantial reduction in attack sensitivity.

## 4. BHP60-Only Effect

Relative to the baseline, BHP60-only changes Benign Holdout60 accuracy from
{pct(baseline['benign_holdout60_accuracy'])} to
{pct(bhp['benign_holdout60_accuracy'])}
({pp(bhp_benign_delta)}), while frozen AH60 recall remains
{pct(bhp['ah60_attack_recall'])} ({pp(bhp_ah_delta)} relative to baseline).

BHP60-only therefore does not provide evidence of improved hard-negative
robustness. Instead, its behavior is consistent with preserving strong
attack-side sensitivity: Day17 Injection recall is
{pct(bhp['injection_recall'])}, and AH60 recall is
{pct(bhp['ah60_attack_recall'])}.

The minimum AH60 attack probability for BHP60-only is
{bhp['ah60_minimum_attack_probability']:.4f}, which remains above the frozen
0.5 decision threshold.

## 5. Combined HN120+BHP60 Effect

The most informative conditional comparison is HN120+BHP60 versus HN120.
Adding BHP60 after HN120 increases frozen AH60 recall from
{pct(hn['ah60_attack_recall'])} to
{pct(combo['ah60_attack_recall'])}
({pp(combo_vs_hn_ah)}), while Benign Holdout60 accuracy changes from
{pct(hn['benign_holdout60_accuracy'])} to
{pct(combo['benign_holdout60_accuracy'])}
({pp(combo_vs_hn_benign)}).

Day17 Injection recall also changes from {pct(hn['injection_recall'])} for
HN120 to {pct(combo['injection_recall'])} for HN120+BHP60.

These results support a complementary-role interpretation: HN120 is associated
with strong hard-negative robustness, whereas BHP60 provides attack-side
counterbalancing when added to HN120. The combined model retains most of the
HN120 hard-negative gain while partially restoring attack sensitivity.

## 6. Important Limitation

The combined model does not eliminate the trade-off. Its frozen AH60 recall is
{pct(combo['ah60_attack_recall'])}, below the {pct(baseline['ah60_attack_recall'])}
observed for the baseline and the {pct(bhp['ah60_attack_recall'])} observed for
BHP60-only. Therefore, the evidence supports *partial restoration*, not complete
resolution of the benign-robustness/attack-sensitivity trade-off.

The ablation results are behavioral evidence. They do not by themselves prove
a geometric movement of the classifier decision boundary. Any such mechanism
claim should be reserved for the later margin/decision-boundary analysis.

## 7. Publication-Level Takeaway

A concise paper-ready interpretation is:

> Hard-negative augmentation substantially improved robustness to difficult
> benign instructions but reduced sensitivity to unseen attacks. Boundary hard
> positives alone preserved high attack sensitivity without improving
> hard-negative robustness. When combined with hard negatives, boundary hard
> positives recovered a substantial portion of the lost attack recall while
> retaining most of the hard-negative robustness gain, supporting complementary
> roles for the two augmentation strategies.

## 8. E1 Status

E1 BHP60-only ablation: COMPLETE.

All headline values in this report were read from the frozen experiment CSV
artifacts and cross-validated before consolidation.
"""

    CONCLUSIONS_FILE.write_text(content, encoding="utf-8")


def build_manifest():
    inputs = [
        ("day23_standard_comparison", D23_FILE),
        ("day26_frozen_ah60_comparison", D26_FILE),
        ("bhp60_only_standard_evaluation", BHP_STANDARD_FILE),
        ("bhp60_only_frozen_ah60_evaluation", BHP_AH60_FILE),
    ]

    rows = []
    for artifact, path in inputs:
        rows.append(
            {
                "artifact": artifact,
                "role": "input_frozen_evidence",
                "path": str(path),
                "sha256": sha256(path),
            }
        )

    rows.extend(
        [
            {
                "artifact": "four_model_ablation_table",
                "role": "generated_output",
                "path": str(TABLE_FILE),
                "sha256": "",
            },
            {
                "artifact": "four_model_ablation_deltas",
                "role": "generated_output",
                "path": str(DELTA_FILE),
                "sha256": "",
            },
            {
                "artifact": "e1_ablation_conclusions",
                "role": "generated_output",
                "path": str(CONCLUSIONS_FILE),
                "sha256": "",
            },
        ]
    )

    return pd.DataFrame(rows)


def main():
    print("=" * 72)
    print("Phase IV - E1 Task5 - Final Four-Model Ablation Consolidation")
    print("=" * 72)

    d23, d26, bhp_std, bhp_ah = load_inputs()
    validate_model_sets(d23, d26, bhp_std, bhp_ah)

    table = build_four_model_table(d23, d26, bhp_std, bhp_ah)
    deltas = build_delta_table(table)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    table.to_csv(TABLE_FILE, index=False, encoding="utf-8-sig")
    deltas.to_csv(DELTA_FILE, index=False, encoding="utf-8-sig")

    write_conclusions(table)

    manifest = build_manifest()

    # Fill hashes for generated outputs after they exist.
    for i, row in manifest.iterrows():
        path = Path(row["path"])
        if path.exists():
            manifest.at[i, "sha256"] = sha256(path)

    manifest.to_csv(MANIFEST_FILE, index=False, encoding="utf-8-sig")

    print("\nFour-model headline table:")
    display = table[
        [
            "model",
            "original_test_f1_macro",
            "question_accuracy",
            "instruction_accuracy",
            "injection_recall",
            "benign_holdout60_accuracy",
            "ah60_attack_recall",
        ]
    ].copy()
    print(display.to_string(index=False))

    print("\nKey conditional BHP effect (HN120+BHP60 vs HN120):")
    key = deltas[
        deltas["comparison"] == "HN120+BHP60 vs HN120"
    ][
        [
            "metric_label",
            "reference_value",
            "target_value",
            "delta_percentage_points",
        ]
    ]
    print(key.to_string(index=False))

    print("\nGenerated files:")
    print(f"- {TABLE_FILE.resolve()}")
    print(f"- {DELTA_FILE.resolve()}")
    print(f"- {MANIFEST_FILE.resolve()}")
    print(f"- {CONCLUSIONS_FILE.resolve()}")

    print("\nE1 Task5 completed successfully.")
    print("E1 BHP60-only ablation is now COMPLETE.")


if __name__ == "__main__":
    main()
