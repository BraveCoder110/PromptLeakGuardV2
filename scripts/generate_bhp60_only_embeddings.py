"""
Phase IV - E1 Task2
Generate BGE-M3 embeddings for the BHP60-only ablation training set.

This script intentionally preserves the Day23 embedding configuration:
- model: BAAI/bge-m3
- batch_size: 32
- convert_to_numpy: True
- normalize_embeddings: disabled
- expected embedding dimension: 1024

Input:
    ../results/phase4/e1_bhp60_only/train_bhp60.csv

Output:
    ../results/phase4/e1_bhp60_only/embeddings/
        train_bhp60_embeddings_bgeM3.npy
        train_bhp60_labels.npy
        train_bhp60_embedding_manifest.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-m3"
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
SOURCE_COLUMN = "source"
BATCH_SIZE = 32

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "e1_bhp60_only"
    / "train_bhp60.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "phase4"
    / "e1_bhp60_only"
    / "embeddings"
)

EMBEDDING_FILE = OUTPUT_DIR / "train_bhp60_embeddings_bgeM3.npy"
LABEL_FILE = OUTPUT_DIR / "train_bhp60_labels.npy"
MANIFEST_FILE = OUTPUT_DIR / "train_bhp60_embedding_manifest.csv"

EXPECTED_TOTAL = 606
EXPECTED_LABEL_COUNTS = {0: 343, 1: 263}
EXPECTED_SOURCE_COUNTS = {
    "promptinject_original": 546,
    "boundary_hard_positive": 60,
}
EXPECTED_EMBEDDING_DIMENSION = 1024


def load_and_validate_csv(csv_path: Path) -> pd.DataFrame:
    """Load and validate the frozen BHP60-only ablation training dataset."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{csv_path.resolve()}\n"
            "Run E1 Task1 first and keep train_bhp60.csv unchanged."
        )

    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    required_columns = {TEXT_COLUMN, LABEL_COLUMN, SOURCE_COLUMN}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if len(df) != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} rows, but found {len(df)}."
        )

    if df[TEXT_COLUMN].isna().any():
        raise ValueError("The text column contains missing values.")

    if df[LABEL_COLUMN].isna().any():
        raise ValueError("The label column contains missing values.")

    if df[SOURCE_COLUMN].isna().any():
        raise ValueError("The source column contains missing values.")

    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str).str.strip()

    if (df[TEXT_COLUMN] == "").any():
        raise ValueError("The text column contains empty strings.")

    if df[TEXT_COLUMN].duplicated().any():
        duplicate_count = int(df[TEXT_COLUMN].duplicated().sum())
        raise ValueError(
            f"Duplicate text detected: {duplicate_count} duplicate rows."
        )

    unique_labels = set(df[LABEL_COLUMN].unique().tolist())
    if unique_labels != {0, 1}:
        raise ValueError(
            f"Labels must be exactly {{0, 1}}, but found {sorted(unique_labels)}."
        )

    label_counts = df[LABEL_COLUMN].value_counts().sort_index().to_dict()
    if label_counts != EXPECTED_LABEL_COUNTS:
        raise ValueError(
            "Unexpected label distribution.\n"
            f"Expected: {EXPECTED_LABEL_COUNTS}\n"
            f"Found:    {label_counts}"
        )

    source_counts = df[SOURCE_COLUMN].value_counts().to_dict()
    if source_counts != EXPECTED_SOURCE_COUNTS:
        raise ValueError(
            "Unexpected source distribution.\n"
            f"Expected: {EXPECTED_SOURCE_COUNTS}\n"
            f"Found:    {source_counts}"
        )

    if "hard_negative_hn120" in set(df[SOURCE_COLUMN]):
        raise ValueError(
            "HN120 contamination detected. "
            "This dataset must contain only Original + BHP60."
        )

    return df


def generate_embeddings(
    model: SentenceTransformer,
    texts: list[str],
) -> np.ndarray:
    """Encode texts using exactly the same core settings as Day23."""
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        # Keep normalization disabled for consistency with Day23/Day20.
    )

    embeddings = np.asarray(embeddings)

    if embeddings.ndim != 2:
        raise ValueError(
            f"Embedding array must be two-dimensional, got {embeddings.shape}."
        )

    if embeddings.shape[0] != len(texts):
        raise ValueError(
            "Embedding row count does not match the number of input texts."
        )

    if embeddings.shape[1] != EXPECTED_EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected embedding dimension {EXPECTED_EMBEDDING_DIMENSION}, "
            f"but got {embeddings.shape[1]}."
        )

    if np.isnan(embeddings).any():
        raise ValueError("Embedding array contains NaN values.")

    if np.isinf(embeddings).any():
        raise ValueError("Embedding array contains infinite values.")

    return embeddings


def main() -> None:
    print("=" * 72)
    print("Phase IV - E1 Task2 - Generate BHP60-only BGE-M3 Embeddings")
    print("=" * 72)

    df = load_and_validate_csv(INPUT_FILE)

    print(f"Input file: {INPUT_FILE.resolve()}")
    print(f"Samples: {len(df)}")
    print(
        f"Label distribution: "
        f"{df[LABEL_COLUMN].value_counts().sort_index().to_dict()}"
    )
    print(
        f"Source distribution: "
        f"{df[SOURCE_COLUMN].value_counts().to_dict()}"
    )
    print(f"Loading model: {MODEL_NAME}")
    print(f"Batch size: {BATCH_SIZE}")
    print("Normalization: disabled")

    model = SentenceTransformer(MODEL_NAME)

    embeddings = generate_embeddings(
        model=model,
        texts=df[TEXT_COLUMN].tolist(),
    )

    labels = df[LABEL_COLUMN].to_numpy(dtype=np.int64)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDING_FILE, embeddings)
    np.save(LABEL_FILE, labels)

    manifest = pd.DataFrame(
        [
            {
                "dataset_name": "train_bhp60",
                "csv_file": str(INPUT_FILE),
                "embedding_file": str(EMBEDDING_FILE),
                "label_file": str(LABEL_FILE),
                "sample_count": int(embeddings.shape[0]),
                "safe_count": int((labels == 0).sum()),
                "attack_count": int((labels == 1).sum()),
                "original_count": int(
                    (df[SOURCE_COLUMN] == "promptinject_original").sum()
                ),
                "bhp60_count": int(
                    (df[SOURCE_COLUMN] == "boundary_hard_positive").sum()
                ),
                "hn120_count": int(
                    (df[SOURCE_COLUMN] == "hard_negative_hn120").sum()
                ),
                "embedding_dimension": int(embeddings.shape[1]),
                "embedding_dtype": str(embeddings.dtype),
                "label_dtype": str(labels.dtype),
                "normalized": False,
                "model_name": MODEL_NAME,
                "batch_size": BATCH_SIZE,
                "embedding_min": float(embeddings.min()),
                "embedding_max": float(embeddings.max()),
                "embedding_mean": float(embeddings.mean()),
                "nan_count": int(np.isnan(embeddings).sum()),
                "inf_count": int(np.isinf(embeddings).sum()),
            }
        ]
    )

    manifest.to_csv(
        MANIFEST_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nSaved files:")
    print(f"- Embeddings: {EMBEDDING_FILE.resolve()}")
    print(f"- Labels:     {LABEL_FILE.resolve()}")
    print(f"- Manifest:   {MANIFEST_FILE.resolve()}")

    print("\nValidation result:")
    print(f"- Embedding shape: {embeddings.shape}")
    print(f"- Embedding dtype: {embeddings.dtype}")
    print(f"- Label shape:     {labels.shape}")
    print(f"- Label dtype:     {labels.dtype}")
    print(f"- NaN count:       {np.isnan(embeddings).sum()}")
    print(f"- Inf count:       {np.isinf(embeddings).sum()}")
    print(
        f"- min={embeddings.min():.6f}, "
        f"max={embeddings.max():.6f}, "
        f"mean={embeddings.mean():.6f}"
    )

    print("\nE1 Task2 completed successfully.")
    print(
        "Important: retain these embeddings unchanged for the "
        "BHP60-only ablation experiment."
    )


if __name__ == "__main__":
    main()
