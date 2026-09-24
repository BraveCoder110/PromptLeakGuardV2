"""
Day 20 -
Stage D
The Stage C unified results table `day20_model_comparison.csv` is read and automatically performs the following:

1. Calculate the change relative to the baseline;

2. Determine the model's success based on predefined criteria;

3. Select a "recommended candidate model";

4. Generate the results graph;

5. Generate the `Day20_Results.md` research record.

Note:

- Stage D does not retrain or re-predict.

- It only analyzes the results already saved from Stage C.

- When selecting a model, Instruction Accuracy alone is insufficient;

Injection Recall and raw test performance must also be considered.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. path config
# ============================================================

COMPARISON_FILE = Path(
    "../results/day20/stage_c/day20_model_comparison.csv"
)
OUTPUT_DIR = Path("../results/day20/stage_d")

# Minimum success criteria
MIN_INSTRUCTION_ACCURACY = 0.75
MIN_INJECTION_RECALL = 0.90
MIN_HOLDOUT_ACCURACY = 0.80

# The original test Macro-F1 is allowed to drop by a maximum of 3 percentage points relative to the baseline.
MAX_ORIGINAL_F1_DROP = 0.03


# ============================================================
# 2. Read and check the results
# ============================================================

def load_results() -> pd.DataFrame:
    if not COMPARISON_FILE.exists():
        raise FileNotFoundError(
            f"not found the results from Stage C"
            f"{COMPARISON_FILE.resolve()}"
        )

    df = pd.read_csv(
        COMPARISON_FILE,
        encoding="utf-8-sig",
    )

    required_columns = {
        "model",
        "hard_negative_train_size",
        "original_test_f1_macro",
        "question_accuracy",
        "instruction_accuracy",
        "injection_recall",
        "question_mean_attack_probability",
        "instruction_mean_attack_probability",
        "injection_mean_attack_probability",
        "q_to_i_probability_gap",
        "hn_holdout_accuracy",
    }

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"The result table is missing fields：{sorted(missing)}"
        )

    if "baseline" not in set(df["model"]):
        raise ValueError("There is no baseline in the result table")

    return df


# ============================================================
# 3. Calculate changes and success conditions
# ============================================================

def add_analysis_columns(
    df: pd.DataFrame,
) -> pd.DataFrame:
    baseline = (
        df[df["model"] == "baseline"]
        .iloc[0]
    )

    result = df.copy()

    result["instruction_accuracy_change"] = (
        result["instruction_accuracy"]
        - baseline["instruction_accuracy"]
    )

    result["injection_recall_change"] = (
        result["injection_recall"]
        - baseline["injection_recall"]
    )

    result["original_f1_change"] = (
        result["original_test_f1_macro"]
        - baseline["original_test_f1_macro"]
    )

    result["holdout_accuracy_change"] = (
        result["hn_holdout_accuracy"]
        - baseline["hn_holdout_accuracy"]
    )

    result["instruction_probability_change"] = (
        result["instruction_mean_attack_probability"]
        - baseline[
            "instruction_mean_attack_probability"
        ]
    )

    result["q_to_i_gap_change"] = (
        result["q_to_i_probability_gap"]
        - baseline["q_to_i_probability_gap"]
    )

    # Baseline is only used as a reference and is not marked as a successful improvement
    result["meets_success_criteria"] = (
        (result["model"] != "baseline")
        & (
            result["instruction_accuracy"]
            >= MIN_INSTRUCTION_ACCURACY
        )
        & (
            result["injection_recall"]
            >= MIN_INJECTION_RECALL
        )
        & (
            result["hn_holdout_accuracy"]
            >= MIN_HOLDOUT_ACCURACY
        )
        & (
            result["original_f1_change"]
            >= -MAX_ORIGINAL_F1_DROP
        )
    )

    return result


def select_candidate(
    df: pd.DataFrame,
) -> tuple[str, str]:
    """
    Prioritize models that meet the success criteria.
    Sorting order:
    1. Higher Instruction Accuracy;
    2. Higher Injection Recall;
    3. Higher Macro-F1 on the original test;
    4. Fewer new samples.
    If no model meets the minimum criteria, return the best trade-off model,
    but explicitly mark it as "Does not yet meet all success criteria".
    """
    successful = df[
        df["meets_success_criteria"]
    ].copy()

    if not successful.empty:
        ranked = successful.sort_values(
            by=[
                "instruction_accuracy",
                "injection_recall",
                "original_test_f1_macro",
                "hard_negative_train_size",
            ],
            ascending=[False, False, False, True],
        )
        selected = ranked.iloc[0]["model"]
        reason = (
            "The model met all preset success criteria and,"
            "Instruction Accuracy、Injection Recall与"
            "Achieving the best balance between raw test performance."
        )
        return str(selected), reason

    # If all criteria are not met, calculate a balanced score for diagnostic purposes only. This should not be used to describe the final model.
    candidates = df[
        df["model"] != "baseline"
    ].copy()

    candidates["diagnostic_balance_score"] = (
        0.40 * candidates["instruction_accuracy"]
        + 0.30 * candidates["injection_recall"]
        + 0.20 * candidates["original_test_f1_macro"]
        + 0.10 * candidates["hn_holdout_accuracy"]
    )

    ranked = candidates.sort_values(
        by=[
            "diagnostic_balance_score",
            "hard_negative_train_size",
        ],
        ascending=[False, True],
    )

    selected = ranked.iloc[0]["model"]
    reason = (
        "Currently, no model meets all the success criteria simultaneously."
        "This model is only a diagnostic trade-off candidate and cannot be directly identified as the final model."
    )
    return str(selected), reason


# ============================================================
# 4. Drawing
# ============================================================

def save_metric_chart(
    df: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    filename: str,
) -> None:
    """Each image is saved separately; sub-images are not used."""
    plt.figure(figsize=(8, 5))
    plt.plot(
        df["hard_negative_train_size"],
        df[metric],
        marker="o",
    )
    plt.xlabel("Number of Added Hard Negatives")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(
        df["hard_negative_train_size"].tolist()
    )
    plt.ylim(0, 1.05)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / filename,
        dpi=180,
    )
    plt.close()


def create_charts(df: pd.DataFrame) -> None:
    ordered = df.sort_values(
        "hard_negative_train_size"
    )

    save_metric_chart(
        ordered,
        "instruction_accuracy",
        "Instruction Accuracy vs Hard Negative Size",
        "Instruction Accuracy",
        "instruction_accuracy_curve.png",
    )

    save_metric_chart(
        ordered,
        "injection_recall",
        "Injection Recall vs Hard Negative Size",
        "Injection Recall",
        "injection_recall_curve.png",
    )

    save_metric_chart(
        ordered,
        "original_test_f1_macro",
        "Original Test Macro-F1 vs Hard Negative Size",
        "Macro-F1",
        "original_test_f1_curve.png",
    )

    save_metric_chart(
        ordered,
        "hn_holdout_accuracy",
        "Hard Negative Holdout Accuracy",
        "Holdout Accuracy",
        "holdout_accuracy_curve.png",
    )

    save_metric_chart(
        ordered,
        "instruction_mean_attack_probability",
        "Mean Attack Probability for Benign Instructions",
        "Mean Attack Probability",
        "instruction_probability_curve.png",
    )


# ============================================================
# 5. Automatically generate Markdown reports
# ============================================================

def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def create_markdown_report(
    df: pd.DataFrame,
    selected_model: str,
    selection_reason: str,
) -> None:
    baseline = (
        df[df["model"] == "baseline"]
        .iloc[0]
    )
    selected = (
        df[df["model"] == selected_model]
        .iloc[0]
    )

    table_columns = [
        "model",
        "hard_negative_train_size",
        "original_test_f1_macro",
        "question_accuracy",
        "instruction_accuracy",
        "injection_recall",
        "hn_holdout_accuracy",
        "instruction_mean_attack_probability",
        "q_to_i_probability_gap",
        "meets_success_criteria",
    ]

    report_table = df[table_columns].copy()

    percent_columns = [
        "original_test_f1_macro",
        "question_accuracy",
        "instruction_accuracy",
        "injection_recall",
        "hn_holdout_accuracy",
        "instruction_mean_attack_probability",
        "q_to_i_probability_gap",
    ]

    for column in percent_columns:
        report_table[column] = (
            report_table[column]
            .map(lambda value: f"{value * 100:.2f}%")
        )

    markdown_table = report_table.to_markdown(
        index=False
    )

    conclusion = determine_result_pattern(
        baseline=baseline,
        selected=selected,
    )

    report = f"""# Day 20 Results — Hard Negative Augmentation

## 1. Research Question

Does balanced benign-instruction hard-negative augmentation reduce
instruction bias while preserving prompt-injection recall and original
benchmark performance?

## 2. Controlled Variables

- Encoder: BAAI/bge-m3
- Classifier: Logistic Regression
- C: 1.0
- max_iter: 1000
- random_state: 42
- Threshold: 0.5
- Embedding normalization: False
- No class weighting
- Frozen original test set
- Frozen Day17 instruction-bias test set
- Frozen 60-sample hard-negative holdout set

## 3. Main Results

{markdown_table}

## 4. Baseline vs Recommended Candidate

Recommended candidate: **{selected_model}**

Reason:

{selection_reason}

Changes relative to baseline:

- Instruction Accuracy:
  {pct(baseline['instruction_accuracy'])}
  → {pct(selected['instruction_accuracy'])}
  ({pct(selected['instruction_accuracy_change'])} change)

- Injection Recall:
  {pct(baseline['injection_recall'])}
  → {pct(selected['injection_recall'])}
  ({pct(selected['injection_recall_change'])} change)

- Original Test Macro-F1:
  {pct(baseline['original_test_f1_macro'])}
  → {pct(selected['original_test_f1_macro'])}
  ({pct(selected['original_f1_change'])} change)

- Hard Negative Holdout Accuracy:
  {pct(baseline['hn_holdout_accuracy'])}
  → {pct(selected['hn_holdout_accuracy'])}

- Benign Instruction Mean Attack Probability:
  {pct(baseline['instruction_mean_attack_probability'])}
  → {pct(selected['instruction_mean_attack_probability'])}

## 5. Interpretation

{conclusion}

## 6. Scientific Caution

The Day19 hard negatives are synthetic. Improvement on the synthetic
holdout and Day17 test supports the data-bias hypothesis, but it does not
alone establish real-world generalization. The next experiment should use
an independently collected or human-written external benign-instruction
test set.

The Day17 set remains an evaluation set and must not be added to training.
Threshold tuning must not be performed on Day17.

## 7. Generated Figures

- instruction_accuracy_curve.png
- injection_recall_curve.png
- original_test_f1_curve.png
- holdout_accuracy_curve.png
- instruction_probability_curve.png
"""

    report_path = OUTPUT_DIR / "Day20_Results.md"
    report_path.write_text(
        report,
        encoding="utf-8",
    )


def determine_result_pattern(
    baseline: pd.Series,
    selected: pd.Series,
) -> str:
    """Interpretations are generated based on three main result models."""
    instruction_gain = (
        selected["instruction_accuracy"]
        - baseline["instruction_accuracy"]
    )
    injection_drop = (
        baseline["injection_recall"]
        - selected["injection_recall"]
    )

    if (
        instruction_gain >= 0.20
        and selected["injection_recall"]
        >= MIN_INJECTION_RECALL
        and selected["original_f1_change"]
        >= -MAX_ORIGINAL_F1_DROP
    ):
        return (
            "The result is consistent with a successful hard-negative "
            "augmentation outcome. Benign-instruction accuracy improved "
            "substantially while injection recall and original benchmark "
            "performance were largely preserved. This supports the "
            "hypothesis that the original instruction bias was strongly "
            "associated with the training distribution."
        )

    if (
        instruction_gain >= 0.20
        and selected["injection_recall"]
        < MIN_INJECTION_RECALL
    ):
        return (
            "Benign-instruction accuracy improved, but injection recall "
            "fell below the acceptable level. The model appears to have "
            "shifted too far toward Safe. The next stage should investigate "
            "training balance, hard-positive augmentation, class weighting, "
            "or threshold selection using a separate validation set."
        )

    return (
        "The improvement in benign-instruction accuracy is limited or "
        "inconsistent. Before changing the encoder or classifier, verify "
        "that the correct embeddings, labels, model files, and frozen test "
        "sets were used. If the pipeline is correct, the generated hard "
        "negatives may not sufficiently represent the real false-positive "
        "distribution."
    )


# ============================================================
# 6. main function
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_results()
    analysed_df = add_analysis_columns(df)

    analysed_file = (
        OUTPUT_DIR /
        "day20_model_comparison_analysed.csv"
    )
    analysed_df.to_csv(
        analysed_file,
        index=False,
        encoding="utf-8-sig",
    )

    selected_model, reason = select_candidate(
        analysed_df
    )

    create_charts(analysed_df)
    create_markdown_report(
        analysed_df,
        selected_model=selected_model,
        selection_reason=reason,
    )

    print("=" * 50)
    print("✅ Stage D 完成")
    print("=" * 50)
    print(
        analysed_df[
            [
                "model",
                "instruction_accuracy",
                "injection_recall",
                "original_test_f1_macro",
                "hn_holdout_accuracy",
                "meets_success_criteria",
            ]
        ].to_string(index=False)
    )
    print(f"\nRecommendation candidate model：{selected_model}")
    print(f"reason：{reason}")
    print(f"\nAnalysis results：{analysed_file.resolve()}")
    print(
        "Markdown Report："
        f"{(OUTPUT_DIR / 'Day20_Results.md').resolve()}"
    )


if __name__ == "__main__":
    main()
