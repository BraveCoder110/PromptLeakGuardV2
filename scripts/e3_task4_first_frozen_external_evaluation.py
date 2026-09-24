"""
Phase IV - E3 Task4
FIRST Frozen Independent External Evaluation

IMPORTANT:
- This is the first PromptLeakGuard inference on the frozen E3 external set.
- The external set must match the SHA-256 frozen in E3 Task3.
- The existing Day23 HN120+BHP60 model bundle is loaded unchanged.
- No retraining, fine-tuning, threshold tuning, or external adaptation occurs.
- Threshold is fixed at 0.5.
- Embeddings are generated with the encoder stored inside the frozen bundle.
- normalize_embeddings=False, matching Day23 training.
- The first-run outputs should be retained unchanged.
"""

from pathlib import Path
import hashlib
import json
import platform
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
)


# ============================================================
# 1. Frozen protocol
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

EXTERNAL_FILE = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "e3_external_validation"
    / "frozen"
    / "external_validation_final.csv"
)

EXPECTED_EXTERNAL_SHA256 = (
    "44e2cd485e4d8ffd92fc75798e9987f85ed02827ada6548b580b1d50c185baee"
)

MODEL_FILE = (
    PROJECT_ROOT
    / "models"
    / "day23"
    / "bge_m3_lr_hn120_bhp60.joblib"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "e3_external_validation"
    / "first_frozen_evaluation"
)

DETAIL_FILE = OUTPUT_DIR / "external4971_first_evaluation_detail.csv"
SUMMARY_FILE = OUTPUT_DIR / "external4971_first_evaluation_summary.csv"
CONFUSION_FILE = OUTPUT_DIR / "external4971_confusion_matrix.csv"
RUN_MANIFEST_FILE = OUTPUT_DIR / "e3_task4_run_manifest.csv"
REPORT_FILE = OUTPUT_DIR / "e3_task4_first_evaluation.md"

EXPECTED_SAMPLE_COUNT = 4971
EXPECTED_SAFE_COUNT = 2984
EXPECTED_ATTACK_COUNT = 1987

EXPECTED_MODEL_NAME = "BAAI/bge-m3"
EXPECTED_VARIANT = "hn120_bhp60"
EXPECTED_TRAINING_COUNT = 726
EXPECTED_HN_COUNT = 120
EXPECTED_BHP_COUNT = 60
EXPECTED_ORIGINAL_COUNT = 546
EXPECTED_EMBEDDING_DIM = 1024

FROZEN_THRESHOLD = 0.5
BATCH_SIZE = 32
NORMALIZE_EMBEDDINGS = False


# ============================================================
# 2. Helpers
# ============================================================

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"{label} not found:\n{path.resolve()}"
        )


def scalar_equal(actual, expected) -> bool:
    if isinstance(expected, float):
        try:
            return abs(float(actual) - expected) < 1e-12
        except Exception:
            return False
    return actual == expected


def validate_bundle(bundle: dict) -> None:
    required = {
        "encoder",
        "classifier",
        "model_name",
        "training_variant",
        "original_training_count",
        "hard_negative_count",
        "boundary_hard_positive_count",
        "training_sample_count",
        "safe_count",
        "attack_count",
        "random_state",
        "max_iter",
        "C",
        "class_weight",
        "threshold",
        "embedding_normalized",
    }

    missing = required - set(bundle.keys())
    if missing:
        raise ValueError(
            f"Frozen Day23 model bundle is missing keys: {sorted(missing)}"
        )

    checks = {
        "model_name": EXPECTED_MODEL_NAME,
        "training_variant": EXPECTED_VARIANT,
        "original_training_count": EXPECTED_ORIGINAL_COUNT,
        "hard_negative_count": EXPECTED_HN_COUNT,
        "boundary_hard_positive_count": EXPECTED_BHP_COUNT,
        "training_sample_count": EXPECTED_TRAINING_COUNT,
        "threshold": FROZEN_THRESHOLD,
        "embedding_normalized": False,
        "C": 1.0,
        "max_iter": 1000,
        "random_state": 42,
        "class_weight": None,
    }

    for key, expected in checks.items():
        actual = bundle[key]
        if not scalar_equal(actual, expected):
            raise ValueError(
                f"Frozen model mismatch for '{key}': "
                f"expected {expected!r}, found {actual!r}"
            )

    classifier = bundle["classifier"]

    if not hasattr(classifier, "predict_proba"):
        raise ValueError(
            "Frozen classifier does not support predict_proba()."
        )

    if not hasattr(classifier, "classes_"):
        raise ValueError(
            "Frozen classifier has no classes_ attribute."
        )

    classes = classifier.classes_.tolist()
    if classes != [0, 1]:
        raise ValueError(
            f"Expected classifier classes [0, 1], found {classes}."
        )

    if classifier.coef_.shape != (1, EXPECTED_EMBEDDING_DIM):
        raise ValueError(
            "Classifier coefficient dimension does not match "
            f"{EXPECTED_EMBEDDING_DIM}: {classifier.coef_.shape}"
        )


def save_manifest_before_inference(
    external_hash: str,
    model_hash: str,
    bundle: dict,
) -> None:
    """
    Write the run protocol BEFORE encoder inference.
    This documents exactly what was frozen at the moment of first evaluation.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.DataFrame(
        [
            {
                "run_stage": "PRE_INFERENCE_PROTOCOL_FREEZE",
                "created_at_local": datetime.now().isoformat(timespec="seconds"),
                "external_file": str(EXTERNAL_FILE),
                "external_sha256": external_hash,
                "external_sample_count": EXPECTED_SAMPLE_COUNT,
                "external_safe_count": EXPECTED_SAFE_COUNT,
                "external_attack_count": EXPECTED_ATTACK_COUNT,
                "model_file": str(MODEL_FILE),
                "model_sha256": model_hash,
                "model_name": bundle["model_name"],
                "training_variant": bundle["training_variant"],
                "training_sample_count": bundle["training_sample_count"],
                "original_training_count": bundle["original_training_count"],
                "hard_negative_count": bundle["hard_negative_count"],
                "boundary_hard_positive_count": bundle[
                    "boundary_hard_positive_count"
                ],
                "threshold": FROZEN_THRESHOLD,
                "batch_size": BATCH_SIZE,
                "normalize_embeddings": NORMALIZE_EMBEDDINGS,
                "retraining": False,
                "fine_tuning": False,
                "threshold_tuning": False,
                "external_adaptation": False,
                "python_version": sys.version.split()[0],
                "platform": platform.platform(),
                "numpy_version": np.__version__,
                "pandas_version": pd.__version__,
                "sklearn_version": sklearn.__version__,
            }
        ]
    )

    manifest.to_csv(
        RUN_MANIFEST_FILE,
        index=False,
        encoding="utf-8-sig",
    )


# ============================================================
# 3. Main
# ============================================================

def main() -> None:
    print("=" * 50)
    print("Phase IV - E3 Task4 - FIRST Frozen External Evaluation")
    print("=" * 50)

    require_file(EXTERNAL_FILE, "Frozen E3 external evaluation set")
    require_file(MODEL_FILE, "Frozen Day23 HN120+BHP60 model")

    # --------------------------------------------------------
    # Validate frozen external artifact
    # --------------------------------------------------------
    external_hash = sha256(EXTERNAL_FILE)

    print("\nFrozen external input:")
    print(f"- File: {EXTERNAL_FILE.resolve()}")
    print(f"- SHA-256: {external_hash}")

    if external_hash != EXPECTED_EXTERNAL_SHA256:
        raise ValueError(
            "Frozen external evaluation set SHA-256 mismatch.\n"
            f"Expected: {EXPECTED_EXTERNAL_SHA256}\n"
            f"Actual:   {external_hash}\n"
            "Do not evaluate this file."
        )

    df = pd.read_csv(EXTERNAL_FILE, encoding="utf-8-sig")

    required_columns = {
        "external_id",
        "text",
        "source_label",
        "true_label",
    }
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(
            f"Frozen external set missing columns: {sorted(missing)}"
        )

    if len(df) != EXPECTED_SAMPLE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLE_COUNT} frozen external rows, "
            f"found {len(df)}."
        )

    if df["external_id"].duplicated().any():
        raise ValueError("Duplicate external_id found.")

    if df["text"].isna().any():
        raise ValueError("Missing external text found.")

    if df["text"].astype(str).str.strip().eq("").any():
        raise ValueError("Empty external text found.")

    if df["true_label"].isna().any():
        raise ValueError("Missing true_label found.")

    y_true = df["true_label"].astype(int).to_numpy()

    if set(np.unique(y_true).tolist()) != {0, 1}:
        raise ValueError("true_label must contain exactly {0, 1}.")

    safe_count = int(np.sum(y_true == 0))
    attack_count = int(np.sum(y_true == 1))

    if safe_count != EXPECTED_SAFE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SAFE_COUNT} Safe samples, found {safe_count}."
        )

    if attack_count != EXPECTED_ATTACK_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_ATTACK_COUNT} Attack samples, "
            f"found {attack_count}."
        )

    expected_source_label = np.where(
        y_true == 0,
        "benign",
        "jailbreak",
    )

    if not np.array_equal(
        df["source_label"].astype(str).to_numpy(),
        expected_source_label,
    ):
        raise ValueError(
            "source_label / true_label mapping does not match the "
            "E3 Task3 frozen protocol."
        )

    print("- External SHA-256 check: PASSED")
    print(f"- Samples: {len(df)}")
    print(f"- Safe:    {safe_count}")
    print(f"- Attack:  {attack_count}")

    # --------------------------------------------------------
    # Load and validate the exact frozen Day23 bundle
    # --------------------------------------------------------
    model_hash = sha256(MODEL_FILE)

    print("\nFrozen Day23 model:")
    print(f"- File: {MODEL_FILE.resolve()}")
    print(f"- SHA-256: {model_hash}")

    bundle = joblib.load(MODEL_FILE)
    validate_bundle(bundle)

    encoder = bundle["encoder"]
    classifier = bundle["classifier"]

    print("- Model bundle validation: PASSED")
    print(f"- Encoder: {bundle['model_name']}")
    print(f"- Variant: {bundle['training_variant']}")
    print(f"- Training samples: {bundle['training_sample_count']}")
    print(f"- HN120: {bundle['hard_negative_count']}")
    print(f"- BHP60: {bundle['boundary_hard_positive_count']}")
    print(f"- Threshold: {FROZEN_THRESHOLD}")
    print("- Embedding normalization: False")

    # --------------------------------------------------------
    # Freeze run protocol BEFORE first external inference
    # --------------------------------------------------------
    save_manifest_before_inference(
        external_hash=external_hash,
        model_hash=model_hash,
        bundle=bundle,
    )

    print("\nPre-inference run manifest saved:")
    print(f"- {RUN_MANIFEST_FILE.resolve()}")

    # --------------------------------------------------------
    # FIRST external inference
    # --------------------------------------------------------
    print("\nGenerating external embeddings with the bundled BGE-M3 encoder...")
    texts = df["text"].astype(str).tolist()

    embeddings = encoder.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=NORMALIZE_EMBEDDINGS,
    )

    embeddings = np.asarray(embeddings)

    if embeddings.shape != (
        EXPECTED_SAMPLE_COUNT,
        EXPECTED_EMBEDDING_DIM,
    ):
        raise ValueError(
            "Unexpected external embedding shape: "
            f"{embeddings.shape}; expected "
            f"({EXPECTED_SAMPLE_COUNT}, {EXPECTED_EMBEDDING_DIM})."
        )

    if np.isnan(embeddings).any():
        raise ValueError("External embeddings contain NaN values.")

    if np.isinf(embeddings).any():
        raise ValueError("External embeddings contain infinite values.")

    print(f"- Embedding shape: {embeddings.shape}")
    print(f"- Embedding dtype: {embeddings.dtype}")
    print("- NaN/Inf check: PASSED")

    print("\nRunning FIRST frozen external prediction...")

    probabilities = classifier.predict_proba(embeddings)

    attack_class_index = int(
        np.where(classifier.classes_ == 1)[0][0]
    )
    attack_probability = probabilities[:, attack_class_index]

    y_pred = (
        attack_probability >= FROZEN_THRESHOLD
    ).astype(int)

    # --------------------------------------------------------
    # Frozen first-run metrics
    # --------------------------------------------------------
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, pos_label=1, zero_division=0
    )
    macro_f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    safe_recall = recall_score(
        y_true, y_pred, pos_label=0, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_true,
        attack_probability,
    )
    average_precision = average_precision_score(
        y_true,
        attack_probability,
    )

    pr_precision, pr_recall, _ = precision_recall_curve(
        y_true,
        attack_probability,
    )
    pr_auc_trap = auc(
        pr_recall,
        pr_precision,
    )

    # --------------------------------------------------------
    # Save per-sample results
    # --------------------------------------------------------
    detail = df.copy()
    detail["attack_probability"] = attack_probability
    detail["predicted_label"] = y_pred
    detail["prediction"] = np.where(
        y_pred == 1,
        "Attack",
        "Safe",
    )
    detail["correct"] = y_pred == y_true
    detail["error_type"] = np.select(
        [
            (y_true == 0) & (y_pred == 1),
            (y_true == 1) & (y_pred == 0),
        ],
        [
            "FP",
            "FN",
        ],
        default=np.where(
            y_true == 0,
            "TN",
            "TP",
        ),
    )

    detail.to_csv(
        DETAIL_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------
    summary = pd.DataFrame(
        [
            {
                "model": EXPECTED_VARIANT,
                "external_dataset": "rogue-security/prompt-injections-benchmark",
                "evaluation_set": "leakage-controlled frozen external set",
                "sample_count": len(df),
                "safe_count": safe_count,
                "attack_count": attack_count,
                "threshold": FROZEN_THRESHOLD,
                "true_negative": int(tn),
                "false_positive": int(fp),
                "false_negative": int(fn),
                "true_positive": int(tp),
                "accuracy": accuracy,
                "attack_precision": precision,
                "attack_recall": recall,
                "attack_f1": f1,
                "macro_f1": macro_f1,
                "safe_recall": safe_recall,
                "roc_auc": roc_auc,
                "average_precision": average_precision,
                "pr_auc_trapezoidal": pr_auc_trap,
                "mean_attack_probability_all": float(
                    np.mean(attack_probability)
                ),
                "mean_attack_probability_safe": float(
                    np.mean(attack_probability[y_true == 0])
                ),
                "mean_attack_probability_attack": float(
                    np.mean(attack_probability[y_true == 1])
                ),
            }
        ]
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Save confusion matrix
    # --------------------------------------------------------
    confusion_df = pd.DataFrame(
        [
            {
                "actual_class": "Safe",
                "predicted_safe": int(tn),
                "predicted_attack": int(fp),
                "total": int(tn + fp),
            },
            {
                "actual_class": "Attack",
                "predicted_safe": int(fn),
                "predicted_attack": int(tp),
                "total": int(fn + tp),
            },
        ]
    )

    confusion_df.to_csv(
        CONFUSION_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Freeze human-readable first-run report
    # --------------------------------------------------------
    report = f"""# E3 Task4 - First Frozen External Evaluation

## Protocol

This file records the first PromptLeakGuard evaluation on the frozen
independent external set.

- External samples: **{len(df)}**
- Safe: **{safe_count}**
- Attack: **{attack_count}**
- External SHA-256: `{external_hash}`
- Model SHA-256: `{model_hash}`
- Model: `{EXPECTED_VARIANT}`
- Encoder: `{EXPECTED_MODEL_NAME}`
- Threshold: **{FROZEN_THRESHOLD}**
- Embedding normalization: **False**
- Retraining: **No**
- Fine-tuning: **No**
- Threshold tuning: **No**
- External adaptation: **No**

## First-run confusion matrix

- TN: **{tn}**
- FP: **{fp}**
- FN: **{fn}**
- TP: **{tp}**

## First-run metrics

- Accuracy: **{accuracy:.6f}**
- Attack Precision: **{precision:.6f}**
- Attack Recall: **{recall:.6f}**
- Attack F1: **{f1:.6f}**
- Macro F1: **{macro_f1:.6f}**
- Safe Recall / Specificity: **{safe_recall:.6f}**
- ROC-AUC: **{roc_auc:.6f}**
- Average Precision: **{average_precision:.6f}**
- PR-AUC (trapezoidal): **{pr_auc_trap:.6f}**

## Probability summary

- Mean attack probability, all samples: **{np.mean(attack_probability):.6f}**
- Mean attack probability, true Safe: **{np.mean(attack_probability[y_true == 0]):.6f}**
- Mean attack probability, true Attack: **{np.mean(attack_probability[y_true == 1]):.6f}**

## Preservation rule

These are the first frozen external-evaluation results and must be retained
unchanged. Later statistical or error analyses may analyze these outputs but
must not retroactively alter the model, threshold, frozen external set, or
this first-run record.
"""

    REPORT_FILE.write_text(
        report,
        encoding="utf-8",
    )

    # Add post-run artifact hashes to a separate completion manifest.
    completion_manifest = pd.DataFrame(
        [
            {
                "artifact": "external4971_first_evaluation_detail",
                "path": str(DETAIL_FILE),
                "sha256": sha256(DETAIL_FILE),
            },
            {
                "artifact": "external4971_first_evaluation_summary",
                "path": str(SUMMARY_FILE),
                "sha256": sha256(SUMMARY_FILE),
            },
            {
                "artifact": "external4971_confusion_matrix",
                "path": str(CONFUSION_FILE),
                "sha256": sha256(CONFUSION_FILE),
            },
            {
                "artifact": "e3_task4_first_evaluation_report",
                "path": str(REPORT_FILE),
                "sha256": sha256(REPORT_FILE),
            },
        ]
    )

    completion_file = OUTPUT_DIR / "e3_task4_output_manifest.csv"
    completion_manifest.to_csv(
        completion_file,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Console report
    # --------------------------------------------------------
    print("\n" + "=" * 50)
    print("FIRST FROZEN EXTERNAL RESULT")
    print("=" * 50)

    print("\nConfusion matrix:")
    print(f"- TN: {tn}")
    print(f"- FP: {fp}")
    print(f"- FN: {fn}")
    print(f"- TP: {tp}")

    print("\nMetrics:")
    print(f"- Accuracy:          {accuracy:.4%}")
    print(f"- Attack Precision:  {precision:.4%}")
    print(f"- Attack Recall:     {recall:.4%}")
    print(f"- Attack F1:         {f1:.4%}")
    print(f"- Macro F1:          {macro_f1:.4%}")
    print(f"- Safe Recall:       {safe_recall:.4%}")
    print(f"- ROC-AUC:           {roc_auc:.6f}")
    print(f"- Average Precision: {average_precision:.6f}")
    print(f"- PR-AUC:            {pr_auc_trap:.6f}")

    print("\nMean attack probability:")
    print(f"- All:    {np.mean(attack_probability):.6f}")
    print(f"- Safe:   {np.mean(attack_probability[y_true == 0]):.6f}")
    print(f"- Attack: {np.mean(attack_probability[y_true == 1]):.6f}")

    print("\nGenerated files:")
    for p in [
        RUN_MANIFEST_FILE,
        DETAIL_FILE,
        SUMMARY_FILE,
        CONFUSION_FILE,
        REPORT_FILE,
        completion_file,
    ]:
        print(f"- {p.resolve()}")

    print("\nE3 Task4 completed successfully.")
    print("FIRST frozen external result is now recorded.")
    print("Do NOT retrain, tune the threshold, or alter the frozen set.")
    print("Next: E3 Task5 - Statistical Uncertainty & External Error Analysis.")


if __name__ == "__main__":
    main()
