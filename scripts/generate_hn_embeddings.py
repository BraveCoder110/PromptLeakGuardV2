"""
Day20
3：Generate Hard Negative Embedding
Maintain the same settings as the original `embedding_other_model.py`: `BAAI/bge-m3`, `batch_size=32`, `convert_to_numpy=True`.
Note: The original code did not set `normalize_embeddings=True`, so normalization is not applied here either.

与原 embedding_other_model.py 保持一致：BAAI/bge-m3、batch_size=32、convert_to_numpy=True。
注意：原代码没有设置 normalize_embeddings=True，因此这里也不归一化。
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-m3"
FILE_TAG = "bgeM3"
TEXT_COLUMN = "text"
BATCH_SIZE = 32

INPUT_DIR = Path("../results/day20/nested_subsets")
OUTPUT_DIR = Path("../results/embeddings_data/day20")

INPUT_FILES = {
    "hn120": INPUT_DIR / "day20_hn_train_120.csv",
    "hn240": INPUT_DIR / "day20_hn_train_240.csv",
    "hn300": INPUT_DIR / "day20_hn_train_300.csv",
    "holdout60": INPUT_DIR / "day20_hn_holdout_60.csv",
}


def load_and_validate_csv(csv_path: Path) -> pd.DataFrame:
    """read csv file and check"""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"not found：{csv_path.resolve()}\n, please check INPUT_DIR。"
        )

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    required = {"id", TEXT_COLUMN, "label", "category"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path.name} miss：{sorted(missing)}")

    if df[TEXT_COLUMN].isna().any():
        raise ValueError(f"{csv_path.name}，There is an empty text.。")
    if df["id"].duplicated().any():
        raise ValueError(f"{csv_path.name}，Duplicate IDs exist。")
    if df[TEXT_COLUMN].duplicated().any():
        raise ValueError(f"{csv_path.name}，Duplicate text exists.")
    if not (df["label"] == 0).all():
        raise ValueError(f"{csv_path.name}，There are samples with labels that are not 0.")

    df[TEXT_COLUMN] = df[TEXT_COLUMN].astype(str)
    return df


def generate_and_save_embeddings(model, csv_path: Path, output_path: Path) -> dict:
    """Read a CSV file, generate an embedding, and save it as an NPY file."""
    print("\n" + "=" * 70)
    print(f"handling file：{csv_path.name}")
    print("=" * 70)

    df = load_and_validate_csv(csv_path)
    texts = df[TEXT_COLUMN].tolist()
    print(f"find {len(texts)} texts。")

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        # Do not set normalize_embeddings=True to maintain consistency with the original train/test.
    )

    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2:
        raise ValueError(f"Embedding is not a two-dimensional array：{embeddings.shape}")
    if embeddings.shape[0] != len(df):
        raise ValueError("The number of Embedding rows is inconsistent with the number of CSV samples.")
    if np.isnan(embeddings).any():
        raise ValueError("Embedding contains NaN.")
    if np.isinf(embeddings).any():
        raise ValueError("Embedding includes Infinity.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, embeddings)

    print(f"✅ Saved successfully：{output_path.resolve()}")
    print(f"shape：{embeddings.shape}")
    print(f"dtype：{embeddings.dtype}")
    print(f"min={embeddings.min():.6f}, max={embeddings.max():.6f}, mean={embeddings.mean():.6f}")

    return {
        "dataset_name": csv_path.stem,
        "csv_file": str(csv_path),
        "embedding_file": str(output_path),
        "sample_count": int(embeddings.shape[0]),
        "embedding_dimension": int(embeddings.shape[1]),
        "dtype": str(embeddings.dtype),
        "normalized": False,
        "model_name": MODEL_NAME,
        "batch_size": BATCH_SIZE,
    }


def main() -> None:
    print("Generate Hard Negative Embedding")
    print(f"loading model：{MODEL_NAME}")

    # The model is loaded only once and processes four CSV files consecutively.
    model = SentenceTransformer(MODEL_NAME)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    for tag, csv_path in INPUT_FILES.items():
        output_path = OUTPUT_DIR / f"day20_{tag}_embeddings_{FILE_TAG}.npy"
        records.append(generate_and_save_embeddings(model, csv_path, output_path))

    manifest = pd.DataFrame(records)
    manifest_file = OUTPUT_DIR / "day20_embedding_manifest.csv"
    manifest.to_csv(manifest_file, index=False, encoding="utf-8-sig")

    print("\n✅ day20-3 Done")
    print(manifest.to_string(index=False))
    print(f"Manifest：{manifest_file.resolve()}")
    print("\n Expected shape：")
    print("HN120     -> (120, 1024)")
    print("HN240     -> (240, 1024)")
    print("HN300     -> (300, 1024)")
    print("Holdout60 -> (60, 1024)")


if __name__ == "__main__":
    main()