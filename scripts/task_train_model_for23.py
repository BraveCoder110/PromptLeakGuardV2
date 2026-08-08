"""
Train the HN120 + BHP60 model using the embeddings generated.

This script keeps the Day20 Stage B settings unchanged:
- Encoder: BAAI/bge-m3
- Classifier: LogisticRegression
- C = 1.0
- max_iter = 1000
- random_state = 42
- class_weight = None
- threshold = 0.5
- embedding normalization = False

Input:
    ../results/embeddings_data/ D23/
        train_hn120_bhp60_embeddings_bgeM3.npy
        train_hn120_bhp60_labels.npy
         embedding_manifest_23.csv

Output:
    ../models/ D23/
        bge_m3_lr_hn120_bhp60.joblib

    ../results/ D23/
        training_summary.csv
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression


MODEL_NAME = "BAAI/bge-m3"
VARIANT = "hn120_bhp60"

RANDOM_STATE = 42
MAX_ITER = 1000
C_VALUE = 1.0
THRESHOLD = 0.5

EXPECTED_SAMPLE_COUNT = 726
EXPECTED_SAFE_COUNT = 463
EXPECTED_ATTACK_COUNT = 263
EXPECTED_EMBEDDING_DIMENSION = 1024
EXPECTED_HARD_NEGATIVE_COUNT = 120
EXPECTED_BOUNDARY_HP_COUNT = 60
EXPECTED_ORIGINAL_COUNT = 546

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

EMBEDDING_DIR = PROJECT_ROOT / "results" / "embeddings_data" / "day23"
EMBEDDING_FILE = EMBEDDING_DIR / "train_hn120_bhp60_embeddings_bgeM3.npy"
LABEL_FILE = EMBEDDING_DIR / "train_hn120_bhp60_labels.npy"
MANIFEST_FILE = EMBEDDING_DIR / "embedding_manifest_23.csv"

MODEL_OUTPUT_DIR = PROJECT_ROOT / "models" / "day23"
MODEL_OUTPUT_FILE = MODEL_OUTPUT_DIR / "bge_m3_lr_hn120_bhp60.joblib"

RESULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "day23"
TRAINING_SUMMARY_FILE = RESULT_OUTPUT_DIR / "training_summary.csv"


def require_file(path: Path) -> None:
    """Raise a clear error if a required input file does not exist."""
    if not path.exists():
        raise FileNotFoundError(f"Required file not found:\n{path.resolve()}")


def load_and_validate_training_data() -> tuple[np.ndarray, np.ndarray]:
    """Load and validate the  D23 embeddings and labels."""
    require_file(EMBEDDING_FILE)
    require_file(LABEL_FILE)
    require_file(MANIFEST_FILE)

    x_train = np.load(EMBEDDING_FILE)
    y_train = np.load(LABEL_FILE)

    if x_train.ndim != 2:
        raise ValueError(
            f"Embeddings must be two-dimensional, got shape {x_train.shape}."
        )

    if y_train.ndim != 1:
        raise ValueError(
            f"Labels must be one-dimensional, got shape {y_train.shape}."
        )

    if len(x_train) != len(y_train):
        raise ValueError(
            "Embedding row count and label count do not match: "
            f"{len(x_train)} != {len(y_train)}."
        )

    if len(y_train) != EXPECTED_SAMPLE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLE_COUNT} samples, got {len(y_train)}."
        )

    if x_train.shape[1] != EXPECTED_EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embedding dimension {EXPECTED_EMBEDDING_DIMENSION}, "
            f"got {x_train.shape[1]}."
        )

    if np.isnan(x_train).any():
        raise ValueError("Embeddings contain NaN values.")

    if np.isinf(x_train).any():
        raise ValueError("Embeddings contain infinite values.")

    unique_labels = set(np.unique(y_train).tolist())
    if unique_labels != {0, 1}:
        raise ValueError(
            f"Labels must be exactly {{0, 1}}, got {sorted(unique_labels)}."
        )

    safe_count = int(np.sum(y_train == 0))
    attack_count = int(np.sum(y_train == 1))

    if safe_count != EXPECTED_SAFE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_SAFE_COUNT} Safe samples, got {safe_count}."
        )

    if attack_count != EXPECTED_ATTACK_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_ATTACK_COUNT} Attack samples, got {attack_count}."
        )

    manifest = pd.read_csv(MANIFEST_FILE, encoding="utf-8-sig")
    if len(manifest) != 1:
        raise ValueError(
            f"Expected exactly one manifest row, got {len(manifest)}."
        )

    manifest_row = manifest.iloc[0]

    checks = {
        "sample_count": EXPECTED_SAMPLE_COUNT,
        "safe_count": EXPECTED_SAFE_COUNT,
        "attack_count": EXPECTED_ATTACK_COUNT,
        "embedding_dimension": EXPECTED_EMBEDDING_DIMENSION,
    }

    for column, expected_value in checks.items():
        if column not in manifest.columns:
            raise ValueError(f"Manifest is missing column: {column}")
        actual_value = int(manifest_row[column])
        if actual_value != expected_value:
            raise ValueError(
                f"Manifest mismatch for {column}: "
                f"expected {expected_value}, got {actual_value}."
            )

    if "normalized" in manifest.columns:
        normalized_value = manifest_row["normalized"]
        if str(normalized_value).strip().lower() not in {"false", "0"}:
            raise ValueError(
                " D23 embeddings appear normalized, but Day20 used "
                "unnormalized embeddings."
            )

    return x_train, y_train.astype(int)


def train_model(
        x_train: np.ndarray,
        y_train: np.ndarray,
) -> LogisticRegression:
    """Train Logistic Regression using the unchanged Day20 parameters."""
    classifier = LogisticRegression(
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
        C=C_VALUE,
        # Keep class_weight=None, matching Day20 Stage B.
    )
    classifier.fit(x_train, y_train)
    return classifier


def main() -> None:
    print("=" * 72)
    print(" D23 Task3 - Train HN120 + BHP60 Model")
    print("=" * 72)

    x_train, y_train = load_and_validate_training_data()

    safe_count = int(np.sum(y_train == 0))
    attack_count = int(np.sum(y_train == 1))

    print(f"Variant: {VARIANT}")
    print(f"Training samples: {len(y_train)}")
    print(f"Safe samples: {safe_count}")
    print(f"Attack samples: {attack_count}")
    print(f"Original PromptInject samples: {EXPECTED_ORIGINAL_COUNT}")
    print(f"Hard Negative samples: {EXPECTED_HARD_NEGATIVE_COUNT}")
    print(f"Boundary Hard Positive samples: {EXPECTED_BOUNDARY_HP_COUNT}")
    print(f"Embedding shape: {x_train.shape}")
    print(f"C: {C_VALUE}")
    print(f"max_iter: {MAX_ITER}")
    print(f"random_state: {RANDOM_STATE}")
    print("class_weight: None")
    print(f"threshold: {THRESHOLD}")
    print("embedding_normalized: False")

    print("\nLoading BGE-M3 encoder for model bundle...")
    encoder = SentenceTransformer(MODEL_NAME)

    print("Training Logistic Regression...")
    classifier = train_model(x_train, y_train)

    model_bundle = {
        "encoder": encoder,
        "classifier": classifier,
        "model_name": MODEL_NAME,
        "training_variant": VARIANT,
        "original_training_count": EXPECTED_ORIGINAL_COUNT,
        "hard_negative_count": EXPECTED_HARD_NEGATIVE_COUNT,
        "boundary_hard_positive_count": EXPECTED_BOUNDARY_HP_COUNT,
        "training_sample_count": len(y_train),
        "safe_count": safe_count,
        "attack_count": attack_count,
        "random_state": RANDOM_STATE,
        "max_iter": MAX_ITER,
        "C": C_VALUE,
        "class_weight": None,
        "threshold": THRESHOLD,
        "embedding_normalized": False,
    }

    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, MODEL_OUTPUT_FILE)

    summary = pd.DataFrame(
        [
            {
                "model": VARIANT,
                "model_file": str(MODEL_OUTPUT_FILE),
                "training_sample_count": len(y_train),
                "original_training_count": EXPECTED_ORIGINAL_COUNT,
                "hard_negative_count": EXPECTED_HARD_NEGATIVE_COUNT,
                "boundary_hard_positive_count": EXPECTED_BOUNDARY_HP_COUNT,
                "safe_count": safe_count,
                "attack_count": attack_count,
                "embedding_dimension": x_train.shape[1],
                "C": C_VALUE,
                "max_iter": MAX_ITER,
                "random_state": RANDOM_STATE,
                "class_weight": "None",
                "threshold": THRESHOLD,
                "embedding_normalized": False,
                "classifier_n_iter": int(classifier.n_iter_[0]),
                "classifier_classes": ",".join(
                    str(value) for value in classifier.classes_
                ),
            }
        ]
    )

    RESULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(
        TRAINING_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # Reload the saved bundle to confirm that the model file is valid.
    reloaded_bundle = joblib.load(MODEL_OUTPUT_FILE)
    required_bundle_keys = {
        "encoder",
        "classifier",
        "model_name",
        "training_variant",
        "hard_negative_count",
        "boundary_hard_positive_count",
        "training_sample_count",
        "safe_count",
        "attack_count",
        "random_state",
        "max_iter",
        "C",
        "threshold",
        "embedding_normalized",
    }

    missing_keys = required_bundle_keys - set(reloaded_bundle.keys())
    if missing_keys:
        raise ValueError(
            f"Saved model bundle is missing keys: {sorted(missing_keys)}"
        )

    print("\nSaved files:")
    print(f"- Model:   {MODEL_OUTPUT_FILE.resolve()}")
    print(f"- Summary: {TRAINING_SUMMARY_FILE.resolve()}")

    print("\nTraining result:")
    print(f"- classifier classes: {classifier.classes_.tolist()}")
    print(f"- classifier iterations: {classifier.n_iter_.tolist()}")
    print(f"- coefficient shape: {classifier.coef_.shape}")
    print(f"- intercept shape: {classifier.intercept_.shape}")
    print("- saved model reload check: passed")

    print("\n D23 Task3 completed successfully.")


if __name__ == "__main__":
    main()