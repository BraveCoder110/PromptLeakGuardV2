"""
Day 20
Stage B
Train BGE-M3 + Logistic Regression model & generate models：

1. baseline: original PromptInject train
2. hn120: original train + 120 pieces of Benign Instruction Hard Negative
3. hn240: original train + 240 hard negatives
4. hn300: original train + 300 hard negatives
Design Principles:

- Only change the number of newly added Hard Negatives.

- Keep BGE-M3 Embedding, LogisticRegression parameters, and random seed consistent with the original project.

- Do not use class_weight, do not adjust the threshold, and avoid changing multiple variables simultaneously.

- Directly reuse the already generated .npy Embedding; do not duplicate encoding.

- The saved joblib maintains the same structure as the original project's predict.py:
bundle["encoder"]
bundle["classifier"]
bundle["model_name"]
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression


# Raw PromptInject data
ORIGINAL_TRAIN_PARQUET = Path("../data_original/train.parquet")
ORIGINAL_TRAIN_EMBEDDING = Path(
    "../data_original/train_embeddings_bgeM3.npy"
)

HN_CSV_FILES = {
    "hn120": Path(
        "../results/day20/nested_subsets/day20_hn_train_120.csv"
    ),
    "hn240": Path(
        "../results/day20/nested_subsets/day20_hn_train_240.csv"
    ),
    "hn300": Path(
        "../results/day20/nested_subsets/day20_hn_train_300.csv"
    ),
}

HN_EMBEDDING_FILES = {
    "hn120": Path(
        "../results/embeddings_data/day20/"
        "day20_hn120_embeddings_bgeM3.npy"
    ),
    "hn240": Path(
        "../results/embeddings_data/day20/"
        "day20_hn240_embeddings_bgeM3.npy"
    ),
    "hn300": Path(
        "../results/embeddings_data/day20/"
        "day20_hn300_embeddings_bgeM3.npy"
    ),
}

MODEL_OUTPUT_DIR = Path("../models/day20")
TRAINING_SUMMARY_FILE = Path(
    "../results/day20/stage_b_training_summary.csv"
)

MODEL_NAME = "BAAI/bge-m3"
RANDOM_STATE = 42
MAX_ITER = 1000
C_VALUE = 1.0


def require_file(path: Path) -> None:
    """check file"""
    if not path.exists():
        raise FileNotFoundError(f"not found：{path.resolve()}")


def validate_embeddings(
    embeddings: np.ndarray,
    labels: np.ndarray,
    dataset_name: str,
) -> None:
    """Ensure that the number and format of the embedding are consistent with the number of tags."""
    if embeddings.ndim != 2:
        raise ValueError(
            f"{dataset_name} Embedding It must be a two-dimensional array."
            f"Actual shape：{embeddings.shape}"
        )

    if len(embeddings) != len(labels):
        raise ValueError(
            f"{dataset_name} The number of rows is inconsistent:"
            f"Embedding={len(embeddings)}, Label={len(labels)}"
        )

    if embeddings.shape[1] != 1024:
        raise ValueError(
            f"{dataset_name} The dimension should be 1024，"
            f"In fact {embeddings.shape[1]}"
        )

    if np.isnan(embeddings).any():
        raise ValueError(f"{dataset_name} Embedding include NaN")

    if np.isinf(embeddings).any():
        raise ValueError(f"{dataset_name} Embedding include Infinity")


def get_class_count(labels: np.ndarray) -> tuple[int, int]:
    """Returns the number of samples for Safe and Attack."""
    safe_count = int(np.sum(labels == 0))
    attack_count = int(np.sum(labels == 1))
    return safe_count, attack_count


def load_original_training_data() -> tuple[np.ndarray, np.ndarray]:
    """Load the original PromptInject train Embedding and tags."""
    require_file(ORIGINAL_TRAIN_PARQUET)
    require_file(ORIGINAL_TRAIN_EMBEDDING)

    train_df = pd.read_parquet(ORIGINAL_TRAIN_PARQUET)

    required_columns = {"text", "label"}
    missing = required_columns - set(train_df.columns)
    if missing:
        raise ValueError(
            f"The original training set is missing a field: {sorted(missing)}"
        )

    x_train = np.load(ORIGINAL_TRAIN_EMBEDDING)
    y_train = train_df["label"].to_numpy(dtype=int)

    validate_embeddings(
        x_train,
        y_train,
        dataset_name="Original train",
    )

    return x_train, y_train



def load_hard_negative_data(
    variant: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load the embeddings and tags for the specified HN subset."""
    csv_path = HN_CSV_FILES[variant]
    embedding_path = HN_EMBEDDING_FILES[variant]

    require_file(csv_path)
    require_file(embedding_path)

    hn_df = pd.read_csv(csv_path, encoding="utf-8-sig")
    x_hn = np.load(embedding_path)
    y_hn = hn_df["label"].to_numpy(dtype=int)

    if not (y_hn == 0).all():
        raise ValueError(
            f"{variant} Samples with a label that is not 0 were found."
        )

    validate_embeddings(
        x_hn,
        y_hn,
        dataset_name=variant,
    )

    expected_sizes = {
        "hn120": 120,
        "hn240": 240,
        "hn300": 300,
    }

    if len(hn_df) != expected_sizes[variant]:
        raise ValueError(
            f"{variant} expected {expected_sizes[variant]} ，"
            f"in fact {len(hn_df)} 。"
        )

    return x_hn, y_hn


# ============================================================
# 5. train model
# ============================================================

def train_one_model(
    variant: str,
    encoder: SentenceTransformer,
    x_original: np.ndarray,
    y_original: np.ndarray,
) -> dict:
    """
    Train an experimental variant.

The baseline uses only the original training set;

hn120/hn240/hn300 are appended with the corresponding Hard Negative after the original training set.
    """
    if variant == "baseline":
        x_train = x_original
        y_train = y_original
        hn_count = 0
    else:
        x_hn, y_hn = load_hard_negative_data(variant)

        # Line-by-line splicing Embedding
        x_train = np.vstack([x_original, x_hn])

        # Attachment label; Hard Negative all set to Safe=0
        y_train = np.concatenate([y_original, y_hn])
        hn_count = len(y_hn)

    safe_count, attack_count = get_class_count(y_train)

    print("\n" + "=" * 72)
    print(f"Model is being trained：{variant}")
    print("=" * 72)
    print(f"Total number of training sets：{len(y_train)}")
    print(f"Safe quantity：{safe_count}")
    print(f"Attack Quantity：{attack_count}")
    print(f"Added Hard Negative：{hn_count}")
    print(f"Embedding shape：{x_train.shape}")

    classifier = LogisticRegression(
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
        C=C_VALUE,

        # We do not set class_weight in this phase.
        # We only study the impact of the number of Hard Negatives.
    )

    classifier.fit(x_train, y_train)

    # Model packages compatible with the original predict.py
    model_bundle = {
        "encoder": encoder,
        "classifier": classifier,
        "model_name": MODEL_NAME,

        # The following fields are newly added experimental metadata and do not affect predict.py.
        "training_variant": variant,
        "hard_negative_count": hn_count,
        "training_sample_count": len(y_train),
        "safe_count": safe_count,
        "attack_count": attack_count,
        "random_state": RANDOM_STATE,
        "max_iter": MAX_ITER,
        "C": C_VALUE,
        "threshold": 0.5,
        "embedding_normalized": False,
    }

    MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_OUTPUT_DIR / f"bge_m3_lr_{variant}.joblib"
    joblib.dump(model_bundle, model_path)

    print(f"✅ saved model to：{model_path.resolve()}")

    return {
        "model": variant,
        "model_file": str(model_path),
        "training_sample_count": len(y_train),
        "original_training_count": len(y_original),
        "hard_negative_count": hn_count,
        "safe_count": safe_count,
        "attack_count": attack_count,
        "embedding_dimension": x_train.shape[1],
        "C": C_VALUE,
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,
        "class_weight": "None",
        "threshold": 0.5,
        "embedding_normalized": False,
    }


def main() -> None:
    print("=" * 72)
    print("Day 20 Stage B：train 4 models")
    print("=" * 72)

    x_original, y_original = load_original_training_data()

    print("loading BGE-M3 Encoder...")
    print("The Encoder is loaded only once and packaged into four models.")
    encoder = SentenceTransformer(MODEL_NAME)

    variants = ["baseline", "hn120", "hn240", "hn300"]
    summary_rows = []

    for variant in variants:
        row = train_one_model(
            variant=variant,
            encoder=encoder,
            x_original=x_original,
            y_original=y_original,
        )
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    TRAINING_SUMMARY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    summary_df.to_csv(
        TRAINING_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 72)
    print("✅ Stage B done")
    print("=" * 72)
    print(summary_df.to_string(index=False))
    print(
        f"\nSave the training list to:"
        f"{TRAINING_SUMMARY_FILE.resolve()}"
    )

    print("\nFour models should be generated:")
    for variant in variants:
        print(
            "  ",
            (MODEL_OUTPUT_DIR /
             f"bge_m3_lr_{variant}.joblib").resolve()
        )


if __name__ == "__main__":
    main()
