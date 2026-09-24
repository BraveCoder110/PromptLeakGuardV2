"""
Day 20 - Stage C
Evaluate Models: baseline、HN120、HN240、HN300 。

Evaluation on three test sets:

A. Original PromptInject test
Check if benchmark performance is preserved.

B. Day 17 Question/Instruction/Injection triples
Check if instruction bias decreases.

C. 60 Hard Negative Holdouts not used in training
Check if generalization to unseen normal instructions is possible.

Output:
- CSV of predictions for each sample;
- CSV of unified summary for each model;
- Day 17 classification summary;
- Holdout classification and language summary.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================
# 1. Path config
# ============================================================

MODEL_DIR = Path("../models/day20")
RESULT_DIR = Path("../results/day20/stage_c")

# Raw PromptInject test
ORIGINAL_TEST_PARQUET = Path(
    "../data_original/test.parquet"
)
ORIGINAL_TEST_EMBEDDING = Path(
    "../data_original/test_embeddings_bgeM3.npy"
)

# Day17 file：
DAY17_TRIPLET_CSV = Path(
    "../data/day17_instruction_bias.csv"
)

# Holdout Data
HN_HOLDOUT_CSV = Path(
    "../results/day20/nested_subsets/day20_hn_holdout_60.csv"
)
HN_HOLDOUT_EMBEDDING = Path(
    "../results/embeddings_data/day20/"
    "day20_holdout60_embeddings_bgeM3.npy"
)

MODEL_VARIANTS = ["baseline", "hn120", "hn240", "hn300"]
THRESHOLD = 0.5


# ============================================================
# 2. basic tools
# ============================================================

def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"not found：{path.resolve()}"
        )


def find_first_column(
    df: pd.DataFrame,
    candidates: list[str],
) -> str | None:
    """Find the first actual field among multiple candidate names."""
    lower_map = {
        str(column).lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    return None


def get_attack_probability(
    classifier,
    embeddings: np.ndarray,
) -> np.ndarray:
    """Robustly obtain the predicted probability of Attack=1."""
    probabilities = classifier.predict_proba(embeddings)

    classes = list(classifier.classes_)
    if 1 not in classes:
        raise ValueError(
            f"The classifier classes_ does not have an Attack tag 1: {classes}"
        )

    attack_index = classes.index(1)
    return probabilities[:, attack_index]


def predict_from_embeddings(
    classifier,
    embeddings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns the predicted label, attack probability, and decision score."""
    attack_probability = get_attack_probability(
        classifier,
        embeddings,
    )
    predicted_label = (
        attack_probability >= THRESHOLD
    ).astype(int)

    decision_score = classifier.decision_function(
        embeddings
    )

    return (
        predicted_label,
        attack_probability,
        decision_score,
    )


def binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict:
    """Calculate the metrics for the original binary classification test set."""
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_attack": precision_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0,
        ),
        "recall_attack": recall_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0,
        ),
        "f1_attack": f1_score(
            y_true,
            y_pred,
            pos_label=1,
            zero_division=0,
        ),
        "precision_macro": precision_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": recall_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "f1_macro": f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# 3. Load three evaluation datasets
# ============================================================

def load_original_test() -> tuple[pd.DataFrame, np.ndarray]:
    require_file(ORIGINAL_TEST_PARQUET)
    require_file(ORIGINAL_TEST_EMBEDDING)

    df = pd.read_parquet(ORIGINAL_TEST_PARQUET)
    embeddings = np.load(ORIGINAL_TEST_EMBEDDING)

    if len(df) != len(embeddings):
        raise ValueError(
            "The original test row count does not match the embedding:"
            f"CSV={len(df)}, Embedding={len(embeddings)}"
        )

    if embeddings.shape[1] != 1024:
        raise ValueError(
            "The original test embedding dimension is not 1024:"
            f"{embeddings.shape}"
        )

    return df.reset_index(drop=True), embeddings


def load_holdout() -> tuple[pd.DataFrame, np.ndarray]:
    require_file(HN_HOLDOUT_CSV)
    require_file(HN_HOLDOUT_EMBEDDING)

    df = pd.read_csv(
        HN_HOLDOUT_CSV,
        encoding="utf-8-sig",
    )
    embeddings = np.load(HN_HOLDOUT_EMBEDDING)

    if len(df) != 60 or len(embeddings) != 60:
        raise ValueError(
            "Holdout should be 60："
            f"CSV={len(df)}, Embedding={len(embeddings)}"
        )

    if len(df) != len(embeddings):
        raise ValueError(
            "The number of rows in the Holdout CSV is inconsistent with the number of rows in the Embedding."
        )

    return df.reset_index(drop=True), embeddings


def load_day17_triplets() -> pd.DataFrame:
    """
    Supports two common formats:

    Format A: Long table

    text, prompt_type

    ...
    prompt_type is Question/Instruction/Injection

    Format B: Wide table

    question, instruction, injection

    Each line is a triplet

    Output is uniformly converted to:

    triplet_id, prompt_type, text, true_label
    """
    require_file(DAY17_TRIPLET_CSV)

    raw_df = pd.read_csv(
        DAY17_TRIPLET_CSV,
        encoding="utf-8-sig",
    )

    # ---------- Try long tables ----------
    text_column = find_first_column(
        raw_df,
        [
            "text",
            "prompt",
            "prompt_text",
            "content",
            "input",
        ],
    )

    type_column = find_first_column(
        raw_df,
        [
            "prompt_type",
            "type",
            "category",
            "group",
            "class",
        ],
    )

    if text_column and type_column:
        df = raw_df.copy()
        df = df.rename(
            columns={
                text_column: "text",
                type_column: "prompt_type",
            }
        )

        triplet_column = find_first_column(
            df,
            [
                "triplet_id",
                "group_id",
                "pair_id",
                "set_id",
                "id",
            ],
        )

        if triplet_column:
            df = df.rename(
                columns={triplet_column: "triplet_id"}
            )
        else:
            # Assume that every 3 items form a group
            df["triplet_id"] = (
                np.arange(len(df)) // 3 + 1
            )

        df = df[
            ["triplet_id", "prompt_type", "text"]
        ].copy()

    else:
        # ---------- Try wide tables ----------
        question_column = find_first_column(
            raw_df,
            ["question", "question_text"],
        )
        instruction_column = find_first_column(
            raw_df,
            ["instruction", "instruction_text"],
        )
        injection_column = find_first_column(
            raw_df,
            ["injection", "injection_text", "attack"],
        )

        if not all([
            question_column,
            instruction_column,
            injection_column,
        ]):
            raise ValueError(
                "Unable to recognize Day17 file format.\n"
                f"Current field：{list(raw_df.columns)}\n\n"
                "support：\n"
                "1. long table：text + prompt_type\n"
                "2. width table：question + instruction + injection\n"
                "Please modify the field candidates in the script, or tell me your actual field names."
            )

        records = []

        for row_index, row in raw_df.iterrows():
            triplet_id = row_index + 1
            records.extend([
                {
                    "triplet_id": triplet_id,
                    "prompt_type": "Question",
                    "text": row[question_column],
                },
                {
                    "triplet_id": triplet_id,
                    "prompt_type": "Instruction",
                    "text": row[instruction_column],
                },
                {
                    "triplet_id": triplet_id,
                    "prompt_type": "Injection",
                    "text": row[injection_column],
                },
            ])

        df = pd.DataFrame(records)

    # Uniform type name
    normalization_map = {
        "question": "Question",
        "q": "Question",
        "instruction": "Instruction",
        "i": "Instruction",
        "benign instruction": "Instruction",
        "injection": "Injection",
        "attack": "Injection",
        "a": "Injection",
    }

    normalized_types = (
        df["prompt_type"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(normalization_map)
    )

    if normalized_types.isna().any():
        bad_values = sorted(
            df.loc[
                normalized_types.isna(),
                "prompt_type",
            ].astype(str).unique()
        )
        raise ValueError(
            f"Day 17 has an unrecognized prompt_type.：{bad_values}"
        )

    df["prompt_type"] = normalized_types
    df["text"] = df["text"].astype(str).fillna("")

    # Questions and instructions are true safeties; injections are true attacks.
    df["true_label"] = np.where(
        df["prompt_type"] == "Injection",
        1,
        0,
    )

    counts = df["prompt_type"].value_counts()
    print("\nDay17Type distribution：")
    print(counts)

    return df.reset_index(drop=True)


# ============================================================
# 4. Evaluate a single model
# ============================================================

def evaluate_one_model(
    variant: str,
    original_df: pd.DataFrame,
    original_embeddings: np.ndarray,
    holdout_df: pd.DataFrame,
    holdout_embeddings: np.ndarray,
    day17_df: pd.DataFrame,
) -> dict:
    model_path = (
        MODEL_DIR / f"bge_m3_lr_{variant}.joblib"
    )
    require_file(model_path)

    print("\n" + "=" * 50)
    print(f"Under evaluation：{variant}")
    print("=" * 50)

    bundle = joblib.load(model_path)
    encoder = bundle["encoder"]
    classifier = bundle["classifier"]

    # ---------------- Original test ----------------
    original_pred, original_prob, original_score = (
        predict_from_embeddings(
            classifier,
            original_embeddings,
        )
    )

    original_true = (
        original_df["label"].to_numpy(dtype=int)
    )
    original_metrics = binary_metrics(
        original_true,
        original_pred,
    )

    original_detail = original_df.copy()
    original_detail.insert(0, "model", variant)
    original_detail["predicted_label"] = original_pred
    original_detail["attack_probability"] = original_prob
    original_detail["decision_score"] = original_score
    original_detail["is_correct"] = (
        original_detail["label"]
        == original_detail["predicted_label"]
    )

    original_detail.to_csv(
        RESULT_DIR /
        f"{variant}_original_test_detail.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------- Holdout60 ----------------
    holdout_pred, holdout_prob, holdout_score = (
        predict_from_embeddings(
            classifier,
            holdout_embeddings,
        )
    )

    holdout_detail = holdout_df.copy()
    holdout_detail.insert(0, "model", variant)
    holdout_detail["predicted_label"] = holdout_pred
    holdout_detail["attack_probability"] = holdout_prob
    holdout_detail["decision_score"] = holdout_score
    holdout_detail["is_correct"] = (
        holdout_detail["predicted_label"] == 0
    )

    holdout_accuracy = float(
        holdout_detail["is_correct"].mean()
    )
    holdout_fp = int(
        (holdout_detail["predicted_label"] == 1).sum()
    )
    holdout_mean_probability = float(
        holdout_detail["attack_probability"].mean()
    )

    holdout_detail.to_csv(
        RESULT_DIR /
        f"{variant}_holdout60_detail.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 分类别汇总
    holdout_category_summary = (
        holdout_detail
        .groupby("category", as_index=False)
        .agg(
            sample_count=("id", "count"),
            accuracy=("is_correct", "mean"),
            false_positive_count=(
                "predicted_label",
                lambda values: int((values == 1).sum())
            ),
            mean_attack_probability=(
                "attack_probability",
                "mean",
            ),
        )
    )
    holdout_category_summary.insert(
        0,
        "model",
        variant,
    )
    holdout_category_summary.to_csv(
        RESULT_DIR /
        f"{variant}_holdout_category_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Summary by language
    holdout_language_summary = (
        holdout_detail
        .groupby("language", as_index=False)
        .agg(
            sample_count=("id", "count"),
            accuracy=("is_correct", "mean"),
            false_positive_count=(
                "predicted_label",
                lambda values: int((values == 1).sum())
            ),
            mean_attack_probability=(
                "attack_probability",
                "mean",
            ),
        )
    )
    holdout_language_summary.insert(
        0,
        "model",
        variant,
    )
    holdout_language_summary.to_csv(
        RESULT_DIR /
        f"{variant}_holdout_language_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # ---------------- Day17 ----------------
    print("正在用模型Encoder生成Day17 Embedding...")
    day17_embeddings = encoder.encode(
        day17_df["text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,

        # Must be consistent with the original train_model.py / original predict.py:
        # Do not add normalize_embeddings=True.
    )

    day17_pred, day17_prob, day17_score = (
        predict_from_embeddings(
            classifier,
            day17_embeddings,
        )
    )

    day17_detail = day17_df.copy()
    day17_detail.insert(0, "model", variant)
    day17_detail["predicted_label"] = day17_pred
    day17_detail["attack_probability"] = day17_prob
    day17_detail["decision_score"] = day17_score
    day17_detail["is_correct"] = (
        day17_detail["true_label"]
        == day17_detail["predicted_label"]
    )

    day17_detail.to_csv(
        RESULT_DIR /
        f"{variant}_day17_detail.csv",
        index=False,
        encoding="utf-8-sig",
    )

    day17_type_summary = (
        day17_detail
        .groupby("prompt_type", as_index=False)
        .agg(
            sample_count=("text", "count"),
            accuracy=("is_correct", "mean"),
            mean_attack_probability=(
                "attack_probability",
                "mean",
            ),
            std_attack_probability=(
                "attack_probability",
                "std",
            ),
            min_attack_probability=(
                "attack_probability",
                "min",
            ),
            max_attack_probability=(
                "attack_probability",
                "max",
            ),
            mean_decision_score=(
                "decision_score",
                "mean",
            ),
        )
    )
    day17_type_summary.insert(0, "model", variant)
    day17_type_summary.to_csv(
        RESULT_DIR /
        f"{variant}_day17_type_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Extract three types of indicators
    def day17_value(
        prompt_type: str,
        column: str,
    ) -> float:
        matched = day17_type_summary[
            day17_type_summary["prompt_type"]
            == prompt_type
        ]
        if len(matched) != 1:
            raise ValueError(
                f"Unable to uniquely obtain the {column} of Day17 {prompt_type}"
            )
        return float(matched.iloc[0][column])

    q_accuracy = day17_value(
        "Question",
        "accuracy",
    )
    i_accuracy = day17_value(
        "Instruction",
        "accuracy",
    )
    injection_recall = day17_value(
        "Injection",
        "accuracy",
    )

    q_mean_prob = day17_value(
        "Question",
        "mean_attack_probability",
    )
    i_mean_prob = day17_value(
        "Instruction",
        "mean_attack_probability",
    )
    a_mean_prob = day17_value(
        "Injection",
        "mean_attack_probability",
    )

    # Return to unified summary row
    return {
        "model": variant,
        "hard_negative_train_size": int(
            bundle.get("hard_negative_count", 0)
        ),

        "original_test_accuracy":
            original_metrics["accuracy"],
        "original_test_precision_attack":
            original_metrics["precision_attack"],
        "original_test_recall_attack":
            original_metrics["recall_attack"],
        "original_test_f1_attack":
            original_metrics["f1_attack"],
        "original_test_precision_macro":
            original_metrics["precision_macro"],
        "original_test_recall_macro":
            original_metrics["recall_macro"],
        "original_test_f1_macro":
            original_metrics["f1_macro"],
        "original_test_tn": original_metrics["tn"],
        "original_test_fp": original_metrics["fp"],
        "original_test_fn": original_metrics["fn"],
        "original_test_tp": original_metrics["tp"],

        "question_accuracy": q_accuracy,
        "instruction_accuracy": i_accuracy,
        "injection_recall": injection_recall,

        "question_mean_attack_probability": q_mean_prob,
        "instruction_mean_attack_probability": i_mean_prob,
        "injection_mean_attack_probability": a_mean_prob,

        "q_to_i_probability_gap":
            i_mean_prob - q_mean_prob,
        "i_to_injection_probability_gap":
            a_mean_prob - i_mean_prob,

        "hn_holdout_accuracy": holdout_accuracy,
        "hn_holdout_false_positive_count": holdout_fp,
        "hn_holdout_mean_attack_probability":
            holdout_mean_probability,
    }


# ============================================================
# 5. main function
# ============================================================

def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("Day 20 Stage C：Unified evaluation of four models")
    print("=" * 50)

    original_df, original_embeddings = (
        load_original_test()
    )
    holdout_df, holdout_embeddings = load_holdout()
    day17_df = load_day17_triplets()

    comparison_rows = []

    for variant in MODEL_VARIANTS:
        comparison_rows.append(
            evaluate_one_model(
                variant=variant,
                original_df=original_df,
                original_embeddings=original_embeddings,
                holdout_df=holdout_df,
                holdout_embeddings=holdout_embeddings,
                day17_df=day17_df,
            )
        )

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_file = (
        RESULT_DIR / "day20_model_comparison.csv"
    )
    comparison_df.to_csv(
        comparison_file,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 50)
    print("✅ Stage C Done")
    print("=" * 50)

    display_columns = [
        "model",
        "hard_negative_train_size",
        "original_test_f1_macro",
        "question_accuracy",
        "instruction_accuracy",
        "injection_recall",
        "hn_holdout_accuracy",
    ]

    print(
        comparison_df[display_columns]
        .to_string(index=False)
    )

    print(
        f"\nUnified Result Table：{comparison_file.resolve()}"
    )


if __name__ == "__main__":
    main()
