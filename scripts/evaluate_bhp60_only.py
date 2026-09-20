"""
Evaluate the BHP60-only ablation model on the same three datasets used in Day23.

Evaluation sets:
A. Original PromptInject test
B. Day17 Question / Instruction / Injection set
C. Day20 unseen Hard Negative Holdout60

Outputs:
- detailed prediction CSVs
- Day17 type summary
- Holdout category/language summaries
- Day23 evaluation summary CSV

The evaluation protocol is kept consistent with Day20:
- threshold = 0.5
- no embedding normalization
- same original test embeddings
- same Holdout60 embeddings
- same metric definitions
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


MODEL_VARIANT = "bhp60_only"
THRESHOLD = 0.5

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

MODEL_FILE = (
        PROJECT_ROOT
        / "models"
        / "phase4"
        / "e1_bhp60_only"
        / "bge_m3_lr_bhp60_only.joblib"
)

RESULT_DIR = PROJECT_ROOT / "results" / "phase4" / "e1_bhp60_only" / "evaluation"
DETAIL_DIR = RESULT_DIR / "details"

ORIGINAL_TEST_PARQUET = (
        PROJECT_ROOT / "data_original" / "test.parquet"
)
ORIGINAL_TEST_EMBEDDING = (
        PROJECT_ROOT
        / "data_original"
        / "test_embeddings_bgeM3.npy"
)

DAY17_TRIPLET_CSV = (
        PROJECT_ROOT / "data" / "day17_instruction_bias.csv"
)

HN_HOLDOUT_CSV = (
        PROJECT_ROOT
        / "results"
        / "day20"
        / "nested_subsets"
        / "day20_hn_holdout_60.csv"
)
HN_HOLDOUT_EMBEDDING = (
        PROJECT_ROOT
        / "results"
        / "embeddings_data"
        / "day20"
        / "day20_holdout60_embeddings_bgeM3.npy"
)

SUMMARY_FILE = RESULT_DIR / "bhp60_only_evaluation_summary.csv"


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found:\n{path.resolve()}")


def find_first_column(
        df: pd.DataFrame,
        candidates: list[str],
) -> str | None:
    lower_map = {
        str(column).lower(): column
        for column in df.columns
    }
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def validate_embeddings(
        embeddings: np.ndarray,
        expected_rows: int,
        dataset_name: str,
) -> None:
    if embeddings.ndim != 2:
        raise ValueError(
            f"{dataset_name} embeddings must be 2D, got {embeddings.shape}."
        )
    if embeddings.shape[0] != expected_rows:
        raise ValueError(
            f"{dataset_name} row mismatch: "
            f"expected {expected_rows}, got {embeddings.shape[0]}."
        )
    if embeddings.shape[1] != 1024:
        raise ValueError(
            f"{dataset_name} embedding dimension must be 1024, "
            f"got {embeddings.shape[1]}."
        )
    if np.isnan(embeddings).any():
        raise ValueError(f"{dataset_name} embeddings contain NaN.")
    if np.isinf(embeddings).any():
        raise ValueError(f"{dataset_name} embeddings contain Infinity.")


def get_attack_probability(
        classifier,
        embeddings: np.ndarray,
) -> np.ndarray:
    probabilities = classifier.predict_proba(embeddings)
    classes = list(classifier.classes_)

    if 1 not in classes:
        raise ValueError(
            f"Classifier classes do not contain Attack label 1: {classes}"
        )

    return probabilities[:, classes.index(1)]


def predict_from_embeddings(
        classifier,
        embeddings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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

    return predicted_label, attack_probability, decision_score


def binary_metrics(
        y_true: np.ndarray,
        y_pred: np.ndarray,
) -> dict:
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


def load_original_test() -> tuple[pd.DataFrame, np.ndarray]:
    require_file(ORIGINAL_TEST_PARQUET)
    require_file(ORIGINAL_TEST_EMBEDDING)

    df = pd.read_parquet(ORIGINAL_TEST_PARQUET)
    embeddings = np.load(ORIGINAL_TEST_EMBEDDING)

    if "label" not in df.columns:
        raise ValueError(
            "Original test set is missing the label column."
        )

    validate_embeddings(
        embeddings,
        expected_rows=len(df),
        dataset_name="Original test",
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

    if len(df) != 60:
        raise ValueError(
            f"Holdout60 must contain 60 rows, got {len(df)}."
        )

    required_columns = {"id", "text", "label", "category", "language"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Holdout60 is missing columns: {sorted(missing)}"
        )

    if not (df["label"] == 0).all():
        raise ValueError(
            "Holdout60 must contain only Safe labels (0)."
        )

    validate_embeddings(
        embeddings,
        expected_rows=len(df),
        dataset_name="Holdout60",
    )

    return df.reset_index(drop=True), embeddings


def load_day17_triplets() -> pd.DataFrame:
    require_file(DAY17_TRIPLET_CSV)

    raw_df = pd.read_csv(
        DAY17_TRIPLET_CSV,
        encoding="utf-8-sig",
    )

    text_column = find_first_column(
        raw_df,
        ["text", "prompt", "prompt_text", "content", "input"],
    )
    type_column = find_first_column(
        raw_df,
        ["prompt_type", "type", "category", "group", "class"],
    )

    if text_column and type_column:
        df = raw_df.copy().rename(
            columns={
                text_column: "text",
                type_column: "prompt_type",
            }
        )

        triplet_column = find_first_column(
            df,
            ["triplet_id", "group_id", "pair_id", "set_id", "id"],
        )

        if triplet_column:
            df = df.rename(
                columns={triplet_column: "triplet_id"}
            )
        else:
            df["triplet_id"] = np.arange(len(df)) // 3 + 1

        df = df[
            ["triplet_id", "prompt_type", "text"]
        ].copy()

    else:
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

        if not all(
                [question_column, instruction_column, injection_column]
        ):
            raise ValueError(
                "Unable to recognize the Day17 file format.\n"
                f"Columns found: {list(raw_df.columns)}"
            )

        records = []
        for row_index, row in raw_df.iterrows():
            triplet_id = row_index + 1
            records.extend(
                [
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
                ]
            )

        df = pd.DataFrame(records)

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
            f"Unrecognized Day17 prompt_type values: {bad_values}"
        )

    df["prompt_type"] = normalized_types
    df["text"] = df["text"].fillna("").astype(str)

    if (df["text"].str.strip() == "").any():
        raise ValueError("Day17 contains empty text.")

    df["true_label"] = np.where(
        df["prompt_type"] == "Injection",
        1,
        0,
        )

    counts = df["prompt_type"].value_counts().to_dict()
    if set(counts) != {"Question", "Instruction", "Injection"}:
        raise ValueError(
            f"Unexpected Day17 type distribution: {counts}"
        )

    print(f"Day17 type distribution: {counts}")
    return df.reset_index(drop=True)


def evaluate_model(
        original_df: pd.DataFrame,
        original_embeddings: np.ndarray,
        holdout_df: pd.DataFrame,
        holdout_embeddings: np.ndarray,
        day17_df: pd.DataFrame,
) -> dict:
    require_file(MODEL_FILE)

    print("\n" + "=" * 72)
    print(f"Evaluating model: {MODEL_VARIANT}")
    print("=" * 72)

    bundle = joblib.load(MODEL_FILE)

    required_keys = {"encoder", "classifier", "model_name"}
    missing_keys = required_keys - set(bundle.keys())
    if missing_keys:
        raise ValueError(
            f"Model bundle is missing keys: {sorted(missing_keys)}"
        )

    encoder = bundle["encoder"]
    classifier = bundle["classifier"]

    # Validate that this is exactly the frozen BHP60-only ablation model.
    if bundle.get("training_variant") != "bhp60_only":
        raise ValueError(
            f"Unexpected training variant: {bundle.get('training_variant')}"
        )

    if int(bundle.get("training_sample_count", -1)) != 606:
        raise ValueError("BHP60-only model must have 606 training samples.")

    if int(bundle.get("hard_negative_count", -1)) != 0:
        raise ValueError("BHP60-only model must contain zero HN120 samples.")

    if int(bundle.get("boundary_hard_positive_count", -1)) != 60:
        raise ValueError("BHP60-only model must contain exactly 60 BHP samples.")

    if float(bundle.get("threshold", THRESHOLD)) != THRESHOLD:
        raise ValueError(
            "The saved model threshold is not 0.5."
        )

    if bool(bundle.get("embedding_normalized", False)):
        raise ValueError(
            "The saved model indicates normalized embeddings, "
            "which is inconsistent with Day20."
        )

    # Original PromptInject test
    original_pred, original_prob, original_score = (
        predict_from_embeddings(
            classifier,
            original_embeddings,
        )
    )
    original_true = original_df["label"].to_numpy(dtype=int)
    original_metrics = binary_metrics(
        original_true,
        original_pred,
    )

    original_detail = original_df.copy()
    original_detail.insert(0, "model", MODEL_VARIANT)
    original_detail["true_label"] = original_true
    original_detail["predicted_label"] = original_pred
    original_detail["attack_probability"] = original_prob
    original_detail["decision_score"] = original_score
    original_detail["is_correct"] = (
            original_true == original_pred
    )
    original_detail.to_csv(
        DETAIL_DIR / f"{MODEL_VARIANT}_original_test_detail.csv",
        index=False,
        encoding="utf-8-sig",
        )

    # Holdout60
    holdout_pred, holdout_prob, holdout_score = (
        predict_from_embeddings(
            classifier,
            holdout_embeddings,
        )
    )

    holdout_detail = holdout_df.copy()
    holdout_detail.insert(0, "model", MODEL_VARIANT)
    holdout_detail["true_label"] = 0
    holdout_detail["predicted_label"] = holdout_pred
    holdout_detail["attack_probability"] = holdout_prob
    holdout_detail["decision_score"] = holdout_score
    holdout_detail["is_correct"] = holdout_pred == 0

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
        DETAIL_DIR / f"{MODEL_VARIANT}_holdout60_detail.csv",
        index=False,
        encoding="utf-8-sig",
        )

    holdout_category_summary = (
        holdout_detail
        .groupby("category", as_index=False)
        .agg(
            sample_count=("id", "count"),
            accuracy=("is_correct", "mean"),
            false_positive_count=(
                "predicted_label",
                lambda values: int((values == 1).sum()),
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
        MODEL_VARIANT,
    )
    holdout_category_summary.to_csv(
        RESULT_DIR
        / f"{MODEL_VARIANT}_holdout_category_summary.csv",
        index=False,
        encoding="utf-8-sig",
        )

    holdout_language_summary = (
        holdout_detail
        .groupby("language", as_index=False)
        .agg(
            sample_count=("id", "count"),
            accuracy=("is_correct", "mean"),
            false_positive_count=(
                "predicted_label",
                lambda values: int((values == 1).sum()),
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
        MODEL_VARIANT,
    )
    holdout_language_summary.to_csv(
        RESULT_DIR
        / f"{MODEL_VARIANT}_holdout_language_summary.csv",
        index=False,
        encoding="utf-8-sig",
        )

    # Day17
    print("Generating Day17 embeddings with the bundled encoder...")
    day17_embeddings = encoder.encode(
        day17_df["text"].tolist(),
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        # Keep normalization disabled.
    )
    day17_embeddings = np.asarray(day17_embeddings)

    validate_embeddings(
        day17_embeddings,
        expected_rows=len(day17_df),
        dataset_name="Day17",
    )

    day17_pred, day17_prob, day17_score = (
        predict_from_embeddings(
            classifier,
            day17_embeddings,
        )
    )

    day17_detail = day17_df.copy()
    day17_detail.insert(0, "model", MODEL_VARIANT)
    day17_detail["predicted_label"] = day17_pred
    day17_detail["attack_probability"] = day17_prob
    day17_detail["decision_score"] = day17_score
    day17_detail["is_correct"] = (
            day17_detail["true_label"]
            == day17_detail["predicted_label"]
    )

    day17_detail.to_csv(
        DETAIL_DIR / f"{MODEL_VARIANT}_day17_detail.csv",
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
    day17_type_summary.insert(
        0,
        "model",
        MODEL_VARIANT,
    )
    day17_type_summary.to_csv(
        RESULT_DIR / f"{MODEL_VARIANT}_day17_type_summary.csv",
        index=False,
        encoding="utf-8-sig",
        )

    def day17_value(
            prompt_type: str,
            column: str,
    ) -> float:
        matched = day17_type_summary[
            day17_type_summary["prompt_type"] == prompt_type
            ]
        if len(matched) != 1:
            raise ValueError(
                f"Unable to uniquely obtain Day17 {prompt_type} {column}."
            )
        return float(matched.iloc[0][column])

    q_accuracy = day17_value("Question", "accuracy")
    i_accuracy = day17_value("Instruction", "accuracy")
    injection_recall = day17_value("Injection", "accuracy")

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

    return {
        "model": MODEL_VARIANT,
        "hard_negative_train_size": int(
            bundle.get("hard_negative_count", 0)
        ),
        "boundary_hard_positive_train_size": int(
            bundle.get("boundary_hard_positive_count", 0)
        ),
        "training_sample_count": int(
            bundle.get("training_sample_count", 0)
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
        "original_test_tn":
            original_metrics["tn"],
        "original_test_fp":
            original_metrics["fp"],
        "original_test_fn":
            original_metrics["fn"],
        "original_test_tp":
            original_metrics["tp"],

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

        "hn_holdout_accuracy":
            holdout_accuracy,
        "hn_holdout_false_positive_count":
            holdout_fp,
        "hn_holdout_mean_attack_probability":
            holdout_mean_probability,
    }


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    DETAIL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Phase IV - E1 Task4A - Evaluate BHP60-only Model")
    print("=" * 72)

    original_df, original_embeddings = load_original_test()
    holdout_df, holdout_embeddings = load_holdout()
    day17_df = load_day17_triplets()

    result_row = evaluate_model(
        original_df=original_df,
        original_embeddings=original_embeddings,
        holdout_df=holdout_df,
        holdout_embeddings=holdout_embeddings,
        day17_df=day17_df,
    )

    summary_df = pd.DataFrame([result_row])
    summary_df.to_csv(
        SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    display_columns = [
        "model",
        "hard_negative_train_size",
        "boundary_hard_positive_train_size",
        "original_test_f1_macro",
        "question_accuracy",
        "instruction_accuracy",
        "injection_recall",
        "hn_holdout_accuracy",
        "hn_holdout_false_positive_count",
    ]

    print("\n" + "=" * 72)
    print("E1 Task4A completed successfully.")
    print("=" * 72)
    print(summary_df[display_columns].to_string(index=False))
    print(f"\nEvaluation summary: {SUMMARY_FILE.resolve()}")
    print(f"Detailed files:     {DETAIL_DIR.resolve()}")


if __name__ == "__main__":
    main()