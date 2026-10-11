"""
Day23
Regenerate embeddings for the merged 726 training data samples; the configuration for this file matches that of `generate_hn_embeddings.py`.
Generate BGE-M3 embeddings for the complete HN120 + BHP60 training dataset.

Original training data (546 records) + HN data (120 records) + BHP data (60 records) = 726

Input:
    ../results/day23/train_hn120_bhp60.csv

Output:
    ../results/embeddings_data/day23/
        train_hn120_bhp60_embeddings_bgeM3.npy      BGE-M3 vectors for 726 training texts
        train_hn120_bhp60_labels.npy        726 labels corresponding line-by-line to the embeddings
        embedding_manifest_23.csv           Save shape, dimensions, model, data volume, and numerical check results.

Settings are kept consistent with Day20:
- model: BAAI/bge-m3
- batch_size: 32
- convert_to_numpy: True
- normalize_embeddings: not enabled
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-m3"
FILE_TAG = "bgeM3"
TEXT_COLUMN = "text"
LABEL_COLUMN = "label"
SOURCE_COLUMN = "source"
BATCH_SIZE = 32

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

INPUT_FILE = PROJECT_ROOT / "results" / "day23" / "train_hn120_bhp60.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "embeddings_data" / "day23"

EMBEDDING_FILE = OUTPUT_DIR / "train_hn120_bhp60_embeddings_bgeM3.npy"
LABEL_FILE = OUTPUT_DIR / "train_hn120_bhp60_labels.npy"
MANIFEST_FILE = OUTPUT_DIR / "embedding_manifest_23.csv"


EXPECTED_TOTAL = 726
EXPECTED_LABEL_COUNTS = {0: 463, 1: 263}
EXPECTED_SOURCE_COUNTS = {
    "promptinject_original": 546,
    "hard_negative_hn120": 120,
    "boundary_hard_positive": 60,
}
EXPECTED_EMBEDDING_DIMENSION = 1024


def load_and_validate_csv(csv_path: Path) -> pd.DataFrame:
    """Load and validate the Day23 merged training dataset."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{csv_path.resolve()}\n"
            "Please place train_hn120_bhp60.csv in datasets/day23/."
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

    return df


def generate_embeddings(
        model: SentenceTransformer,
        texts: list[str],
) -> np.ndarray:
    """Encode all training texts with the same BGE-M3 settings as Day20."""
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        # Keep normalization disabled for consistency with Day20.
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
    print("=" * 50)
    print("D23 Generate HN120 + BHP60 Training Embeddings")
    print("=" * 50)

    df = load_and_validate_csv(INPUT_FILE)

    print(f"Input file: {INPUT_FILE.resolve()}")
    print(f"Samples: {len(df)}")
    print(f"Label distribution: {df[LABEL_COLUMN].value_counts().sort_index().to_dict()}")
    print(f"Source distribution: {df[SOURCE_COLUMN].value_counts().to_dict()}")
    print(f"Loading model: {MODEL_NAME}")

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
                "dataset_name": "train_hn120_bhp60",
                "csv_file": str(INPUT_FILE),
                "embedding_file": str(EMBEDDING_FILE),
                "label_file": str(LABEL_FILE),
                "sample_count": int(embeddings.shape[0]),
                "safe_count": int((labels == 0).sum()),
                "attack_count": int((labels == 1).sum()),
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

    print("\nD23 completed successfully.")


if __name__ == "__main__":
    main()