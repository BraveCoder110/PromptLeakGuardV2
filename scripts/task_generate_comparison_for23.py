"""
Generate the final model comparison table for:
1. baseline
2. hn120
3. hn120_bhp60

Inputs:
- Day20 Stage C comparison CSV
- Day23 evaluation summary 23 CSV

Outputs:
- results/day23/day23_model_comparison.csv
- results/day23/day23_model_comparison.md
- results/day23/day23_experiment_summary.md
"""

from pathlib import Path
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DAY20_CANDIDATES = [
    PROJECT_ROOT / "results" / "day20" / "stage_c" / "day20_model_comparison.csv",
    PROJECT_ROOT / "results" / "day20" / "day20_model_comparison.csv", # 最初的文件名，先已改名为stage_c/day20_model_comparison.csv，这里只是做兼容
    ]

DAY23_CANDIDATES = [
    PROJECT_ROOT / "results" / "day23" / "task_evaluation" / "evaluation_summary_23.csv",
    PROJECT_ROOT / "results" / "day23" / "task_evaluation" / "day23_evaluation_summary.csv", # 最初的文件名，先已改名为evaluation_summary_23.csv，这里只是做兼容
    ]

OUTPUT_DIR = PROJECT_ROOT / "results" / "day23"
OUTPUT_CSV = OUTPUT_DIR / "comparison" / "d23_model_comparison.csv" #完整可读对比数据；
OUTPUT_MD = OUTPUT_DIR / "comparison" / "d23_model_comparison.md"   #Markdown对比表
SUMMARY_MD = OUTPUT_DIR / "comparison" / "d23_experiment_summary.md"    #自动生成的新实验结论，可用于周报、论文和ResearchStory。


REQUIRED_COLUMNS = [
    "model",
    "original_test_accuracy",
    "original_test_precision_attack",
    "original_test_recall_attack",
    "original_test_f1_attack",
    "original_test_precision_macro",
    "original_test_recall_macro",
    "original_test_f1_macro",
    "original_test_tn",
    "original_test_fp",
    "original_test_fn",
    "original_test_tp",
    "question_accuracy",
    "instruction_accuracy",
    "injection_recall",
    "question_mean_attack_probability",
    "instruction_mean_attack_probability",
    "injection_mean_attack_probability",
    "q_to_i_probability_gap",
    "i_to_injection_probability_gap",
    "hn_holdout_accuracy",
    "hn_holdout_false_positive_count",
    "hn_holdout_mean_attack_probability",
]


def find_existing_file(candidates: list[Path], label: str) -> Path:
    for path in candidates:
        if path.exists():
            return path

    candidate_text = "\n".join(f"- {path.resolve()}" for path in candidates)
    raise FileNotFoundError(
        f"Could not find {label}. Checked:\n{candidate_text}"
    )


def validate_columns(df: pd.DataFrame, dataset_name: str) -> None:
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"{dataset_name} is missing columns: {sorted(missing)}"
        )


def format_percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        headers = list(df.columns)
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            ]
        for _, row in df.iterrows():
            lines.append(
                "| "
                + " | ".join(str(row[column]) for column in headers)
                + " |"
            )
        return "\n".join(lines)


def main() -> None:
    print("=" * 72)
    print("Day23 Task5 - Generate Model Comparison")
    print("=" * 72)

    day20_file = find_existing_file(
        DAY20_CANDIDATES,
        "Day20 model comparison CSV",
    )
    day23_file = find_existing_file(
        DAY23_CANDIDATES,
        "Day23 evaluation summary CSV",
    )

    day20_df = pd.read_csv(day20_file, encoding="utf-8-sig")
    day23_df = pd.read_csv(day23_file, encoding="utf-8-sig")

    validate_columns(day20_df, "Day20 comparison")
    validate_columns(day23_df, "Day23 evaluation")

    selected_day20 = day20_df[
        day20_df["model"].isin(["baseline", "hn120"])
    ].copy()

    if set(selected_day20["model"]) != {"baseline", "hn120"}:
        raise ValueError(
            "Day20 comparison must contain both baseline and hn120 rows."
        )

    selected_day23 = day23_df[
        day23_df["model"] == "hn120_bhp60"
        ].copy()

    if len(selected_day23) != 1:
        raise ValueError(
            "Day23 evaluation must contain exactly one hn120_bhp60 row."
        )

    comparison = pd.concat(
        [selected_day20, selected_day23],
        ignore_index=True,
        sort=False,
    )

    model_order = {
        "baseline": 0,
        "hn120": 1,
        "hn120_bhp60": 2,
    }
    comparison["_order"] = comparison["model"].map(model_order)
    comparison = (
        comparison
        .sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )

    comparison["boundary_hard_positive_train_size"] = (
        comparison
        .get(
            "boundary_hard_positive_train_size",
            pd.Series([0] * len(comparison)),
        )
        .fillna(0)
        .astype(int)
    )

    if "hard_negative_train_size" in comparison.columns:
        comparison["hard_negative_train_size"] = (
            comparison["hard_negative_train_size"]
            .fillna(0)
            .astype(int)
        )

    output_columns = [
        "model",
        "hard_negative_train_size",
        "boundary_hard_positive_train_size",
        "original_test_accuracy",
        "original_test_precision_attack",
        "original_test_recall_attack",
        "original_test_f1_attack",
        "original_test_f1_macro",
        "original_test_tn",
        "original_test_fp",
        "original_test_fn",
        "original_test_tp",
        "question_accuracy",
        "instruction_accuracy",
        "injection_recall",
        "hn_holdout_accuracy",
        "hn_holdout_false_positive_count",
        "question_mean_attack_probability",
        "instruction_mean_attack_probability",
        "injection_mean_attack_probability",
        "q_to_i_probability_gap",
        "i_to_injection_probability_gap",
        "hn_holdout_mean_attack_probability",
    ]
    comparison = comparison[output_columns]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig",
    )

    compact = comparison[
        [
            "model",
            "original_test_f1_macro",
            "question_accuracy",
            "instruction_accuracy",
            "injection_recall",
            "hn_holdout_accuracy",
            "hn_holdout_false_positive_count",
        ]
    ].copy()

    for column in [
        "original_test_f1_macro",
        "question_accuracy",
        "instruction_accuracy",
        "injection_recall",
        "hn_holdout_accuracy",
    ]:
        compact[column] = compact[column].map(format_percent)

    compact = compact.rename(
        columns={
            "model": "Model",
            "original_test_f1_macro": "Original Macro F1",
            "question_accuracy": "Question Accuracy",
            "instruction_accuracy": "Instruction Accuracy",
            "injection_recall": "Injection Recall",
            "hn_holdout_accuracy": "Holdout60 Accuracy",
            "hn_holdout_false_positive_count": "Holdout60 FP",
        }
    )

    comparison_md = (
            "# Day23 Model Comparison\n\n"
            + dataframe_to_markdown(compact)
            + "\n"
    )
    OUTPUT_MD.write_text(comparison_md, encoding="utf-8")

    indexed = comparison.set_index("model")
    baseline = indexed.loc["baseline"]
    hn120 = indexed.loc["hn120"]
    day23 = indexed.loc["hn120_bhp60"]

    delta_vs_hn120 = {
        "original_f1_macro": (
                day23["original_test_f1_macro"]
                - hn120["original_test_f1_macro"]
        ),
        "instruction_accuracy": (
                day23["instruction_accuracy"]
                - hn120["instruction_accuracy"]
        ),
        "injection_recall": (
                day23["injection_recall"]
                - hn120["injection_recall"]
        ),
        "holdout_accuracy": (
                day23["hn_holdout_accuracy"]
                - hn120["hn_holdout_accuracy"]
        ),
        "holdout_fp": int(
            day23["hn_holdout_false_positive_count"]
            - hn120["hn_holdout_false_positive_count"]
        ),
    }

    success = (
            day23["instruction_accuracy"] >= 0.90
            and day23["injection_recall"] >= 0.75
            and day23["hn_holdout_accuracy"] >= 0.90
    )

    summary_lines = [
        "# Day23 Experiment Summary",
        "",
        "## Research question",
        "",
        "Can Boundary Hard Positive augmentation recover attack recall lost after Hard Negative augmentation while preserving benign-instruction robustness?",
        "",
        "## Core results",
        "",
        dataframe_to_markdown(compact),
        "",
        "## Main finding",
        "",
        (
            f"The HN120+BHP60 model achieved "
            f"{format_percent(day23['instruction_accuracy'])} Instruction Accuracy, "
            f"{format_percent(day23['injection_recall'])} Injection Recall, and "
            f"{format_percent(day23['hn_holdout_accuracy'])} Holdout60 Accuracy."
        ),
        "",
        (
            f"Compared with HN120, Injection Recall changed by "
            f"{delta_vs_hn120['injection_recall'] * 100:+.2f} percentage points, "
            f"Original Macro F1 changed by "
            f"{delta_vs_hn120['original_f1_macro'] * 100:+.2f} percentage points, "
            f"and Holdout60 Accuracy changed by "
            f"{delta_vs_hn120['holdout_accuracy'] * 100:+.2f} percentage points."
        ),
        "",
        (
            "The predefined Day23 success criteria were met."
            if success
            else "The predefined Day23 success criteria were not fully met."
        ),
        "",
        "## Interpretation",
        "",
        (
            "Boundary Hard Positive augmentation successfully restored the model's "
            "ability to detect injection-like attacks in the Day17 development set "
            "without sacrificing Question or Instruction accuracy. The main trade-off "
            "was a small decline in Holdout60 accuracy and an increase in false positives."
        ),
        "",
        "## Important validity note",
        "",
        (
            "Day17 was used during prior error analysis and Boundary Hard Positive design. "
            "Therefore, it should be treated as a development/error-analysis set rather "
            "than a fully unseen final test set. A new unseen injection holdout is still "
            "required for the final paper evaluation."
        ),
        "",
    ]

    SUMMARY_MD.write_text(
        "\n".join(summary_lines),
        encoding="utf-8",
    )

    print("\nCore comparison:")
    print(compact.to_string(index=False))

    print("\nSaved files:")
    print(f"- CSV:        {OUTPUT_CSV.resolve()}")
    print(f"- Markdown:   {OUTPUT_MD.resolve()}")
    print(f"- Summary:    {SUMMARY_MD.resolve()}")

    print("\nDay23 Task5 completed successfully.")


if __name__ == "__main__":
    main()