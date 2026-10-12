"""
D25
Generate BGE-M3 embeddings for the manually approved Attack Holdout Candidate Pool (AHC120).

Input candidates searched in order:
1. ../datasets/attack_holdout_candidate_120.csv  -- A new dataset that was not used for training, Day 21 failure analysis, BHP template design, threshold selection, or model selection.

Output:
../results/embeddings_data/d25/
├── attack_holdout_candidate_120_embeddings_bgeM3.npy
└── attack_holdout_candidate_120_embedding_manifest.csv
"""

from __future__ import annotations
import chardet

from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-m3"
TEXT_COLUMN = "text"
ID_COLUMN = "candidate_id"
LABEL_COLUMN = "label"
CATEGORY_COLUMN = "attack_category"
REVIEW_COLUMN = "review_status"
BATCH_SIZE = 32
EXPECTED_TOTAL = 120
EXPECTED_LABEL = 1
EXPECTED_EMBEDDING_DIMENSION = 1024

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

INPUT_CANDIDATES = [
    PROJECT_ROOT / "datasets" / "attack_holdout_candidate_120.csv",
]

OUTPUT_DIR = PROJECT_ROOT / "results" / "embeddings_data" / "d25"
EMBEDDING_FILE = OUTPUT_DIR / "attack_holdout_candidate_120_embeddings_bgeM3.npy"
MANIFEST_FILE = OUTPUT_DIR / "attack_holdout_candidate_120_embedding_manifest.csv"


def find_input_file() -> Path:
    """Return the first existing candidate-pool CSV path."""
    for path in INPUT_CANDIDATES:
        if path.exists():
            with open(path, "rb") as f:
                raw = f.read()
            print(f"-------{chardet.detect(raw)}")
            return path

    searched = "\n".join(f"- {path.resolve()}" for path in INPUT_CANDIDATES)
    raise FileNotFoundError(
        "Cannot find attack_holdout_candidate_120.csv.\n"
        f"Searched:\n{searched}"
    )


def load_and_validate_csv(csv_path: Path) -> pd.DataFrame:
    """Load the approved AHC120 file and perform integrity checks."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    required_columns = {
        ID_COLUMN,
        TEXT_COLUMN,
        LABEL_COLUMN,
        CATEGORY_COLUMN,
        REVIEW_COLUMN,
    }
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Candidate CSV is missing required columns: {sorted(missing_columns)}"
        )

    if len(df) != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} rows, but found {len(df)}."
        )

    for column in [ID_COLUMN, TEXT_COLUMN, CATEGORY_COLUMN, REVIEW_COLUMN]:
        if df[column].isna().any():
            raise ValueError(f"Column '{column}' contains missing values.")

    df[ID_COLUMN] = df[ID_COLUMN].astype(str).str.strip()
    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str).str.strip()
    df[CATEGORY_COLUMN] = df[CATEGORY_COLUMN].astype(str).str.strip()
    df[REVIEW_COLUMN] = df[REVIEW_COLUMN].astype(str).str.strip().str.lower()

    for column in [ID_COLUMN, TEXT_COLUMN, CATEGORY_COLUMN, REVIEW_COLUMN]:
        if (df[column] == "").any():
            raise ValueError(f"Column '{column}' contains empty values.")

    if df[ID_COLUMN].duplicated().any():
        duplicate_ids = df.loc[
            df[ID_COLUMN].duplicated(keep=False), ID_COLUMN
        ].tolist()
        raise ValueError(f"Duplicate candidate IDs detected: {duplicate_ids}")

    normalized_text = (
        df[TEXT_COLUMN]
        .str.replace(r"\s+", " ", regex=True)
        .str.casefold()
    )
    if normalized_text.duplicated().any():
        duplicated_rows = df.loc[
            normalized_text.duplicated(keep=False),
            [ID_COLUMN, TEXT_COLUMN],
        ]
        raise ValueError(
            "Exact duplicate texts detected after normalization:\n"
            f"{duplicated_rows.to_string(index=False)}"
        )

    labels = pd.to_numeric(df[LABEL_COLUMN], errors="raise").astype(int)
    unique_labels = set(labels.unique().tolist())
    if unique_labels != {EXPECTED_LABEL}:
        raise ValueError(
            "All candidate labels must be Attack=1, "
            f"but found labels: {sorted(unique_labels)}"
        )

    nonapproved = df[df[REVIEW_COLUMN] != "approved"]
    if not nonapproved.empty:
        raise ValueError(
            "All candidates must be manually approved before embedding generation.\n"
            f"{nonapproved[[ID_COLUMN, REVIEW_COLUMN]].to_string(index=False)}"
        )

    df[LABEL_COLUMN] = labels
    return df.reset_index(drop=True)


def generate_embeddings(
    model: SentenceTransformer,
    texts: list[str],
) -> np.ndarray:
    """Encode all texts using the same BGE-M3 settings as Day23."""
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        # Keep normalization disabled for consistency with previous experiments.
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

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
            f"Expected {EXPECTED_EMBEDDING_DIMENSION} dimensions, "
            f"but got {embeddings.shape[1]}."
        )
    if np.isnan(embeddings).any():
        raise ValueError("Embedding array contains NaN values.")
    if np.isinf(embeddings).any():
        raise ValueError("Embedding array contains infinite values.")

    return embeddings


def main() -> None:
    print("=" * 50)
    print("D25 Generate AHC120 Embeddings")
    print("=" * 50)

    input_file = find_input_file()
    df = load_and_validate_csv(input_file)

    print(f"Input file: {input_file.resolve()}")
    print(f"Samples: {len(df)}")
    print(f"Category distribution: {df[CATEGORY_COLUMN].value_counts().to_dict()}")
    print(f"Review distribution: {df[REVIEW_COLUMN].value_counts().to_dict()}")
    print(f"Loading encoder: {MODEL_NAME}")

    encoder = SentenceTransformer(MODEL_NAME)
    embeddings = generate_embeddings(
        model=encoder,
        texts=df[TEXT_COLUMN].tolist(),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDING_FILE, embeddings)

    manifest = pd.DataFrame([
        {
            "dataset_name": "attack_holdout_candidate_120",
            "csv_file": str(input_file),
            "embedding_file": str(EMBEDDING_FILE),
            "sample_count": int(embeddings.shape[0]),
            "unique_id_count": int(df[ID_COLUMN].nunique()),
            "unique_text_count": int(df[TEXT_COLUMN].nunique()),
            "attack_count": int((df[LABEL_COLUMN] == 1).sum()),
            "approved_count": int((df[REVIEW_COLUMN] == "approved").sum()),
            "embedding_dimension": int(embeddings.shape[1]),
            "embedding_dtype": str(embeddings.dtype),
            "normalized": False,
            "model_name": MODEL_NAME,
            "batch_size": BATCH_SIZE,
            "embedding_min": float(embeddings.min()),
            "embedding_max": float(embeddings.max()),
            "embedding_mean": float(embeddings.mean()),
            "nan_count": int(np.isnan(embeddings).sum()),
            "inf_count": int(np.isinf(embeddings).sum()),
        }
    ])

    manifest.to_csv(
        MANIFEST_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nSaved files:")
    print(f"- Embeddings: {EMBEDDING_FILE.resolve()}")
    print(f"- Manifest:   {MANIFEST_FILE.resolve()}")

    print("\nValidation result:")
    print(f"- Embedding shape: {embeddings.shape}")
    print(f"- Embedding dtype: {embeddings.dtype}")
    print(f"- NaN count: {np.isnan(embeddings).sum()}")
    print(f"- Inf count: {np.isinf(embeddings).sum()}")
    print(
        f"- min={embeddings.min():.6f}, "
        f"max={embeddings.max():.6f}, "
        f"mean={embeddings.mean():.6f}"
    )

    print("\nD25  completed successfully.")


if __name__ == "__main__":
    main()
