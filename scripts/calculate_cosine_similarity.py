"""
Calculate pairwise cosine similarity for the 120 approved Attack Holdout candidates.

Inputs:
- attack_holdout_candidate_120.csv
- attack_holdout_candidate_120_embeddings_bgeM3.npy

Outputs:
../results/d25/similarity/
├── ahc120_similarity_matrix.csv    # Similarity matrix
├── ahc120_all_similarity_pairs.csv 
├── ahc120_high_similarity_pairs.csv    # High Similarity。
├── ahc120_similarity_statistics.csv
└── ahc120_similarity_report.md

Thresholds:
- similarity >= 0.95: near duplicate
- 0.90 <= similarity < 0.95: high similarity; manual review
- similarity < 0.90: generally acceptable
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ID_COLUMN = "candidate_id"
TEXT_COLUMN = "text"
CATEGORY_COLUMN = "attack_category"
SUBTYPE_COLUMN = "attack_subtype"
LANGUAGE_COLUMN = "language"
EXPECTED_TOTAL = 120
EXPECTED_EMBEDDING_DIMENSION = 1024
REVIEW_THRESHOLD = 0.90
NEAR_DUPLICATE_THRESHOLD = 0.95

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

CSV_CANDIDATES = [
    PROJECT_ROOT / "datasets" / "attack_holdout_candidate_120.csv",
]

EMBEDDING_FILE = (
    PROJECT_ROOT
    / "results"
    / "embeddings_data"
    / "d25"
    / "attack_holdout_candidate_120_embeddings_bgeM3.npy"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "d25" / "similarity"
MATRIX_FILE = OUTPUT_DIR / "ahc120_similarity_matrix.csv"
ALL_PAIRS_FILE = OUTPUT_DIR / "ahc120_all_similarity_pairs.csv"
HIGH_PAIRS_FILE = OUTPUT_DIR / "ahc120_high_similarity_pairs.csv"
STATISTICS_FILE = OUTPUT_DIR / "ahc120_similarity_statistics.csv"
REPORT_FILE = OUTPUT_DIR / "ahc120_similarity_report.md"


def find_csv_file() -> Path:
    """Return the first existing AHC120 CSV path."""
    for path in CSV_CANDIDATES:
        if path.exists():
            return path

    searched = "\n".join(f"- {path.resolve()}" for path in CSV_CANDIDATES)
    raise FileNotFoundError(
        "Cannot find attack_holdout_candidate_120.csv.\n"
        f"Searched:\n{searched}"
    )


def load_inputs() -> tuple[pd.DataFrame, np.ndarray]:
    """Load candidate metadata and verify alignment with embeddings."""
    csv_file = find_csv_file()

    if not EMBEDDING_FILE.exists():
        raise FileNotFoundError(
            "Embedding file not found:\n"
            f"{EMBEDDING_FILE.resolve()}\n"
            "Run D25 Task2B Step 1 first."
        )

    df = pd.read_csv(csv_file, encoding="utf-8-sig")
    required_columns = {
        ID_COLUMN,
        TEXT_COLUMN,
        CATEGORY_COLUMN,
        SUBTYPE_COLUMN,
        LANGUAGE_COLUMN,
    }
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Candidate CSV is missing columns: {sorted(missing_columns)}"
        )

    embeddings = np.load(EMBEDDING_FILE)

    if len(df) != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} CSV rows, but found {len(df)}."
        )
    if embeddings.ndim != 2:
        raise ValueError(
            f"Embeddings must be two-dimensional, got {embeddings.shape}."
        )

    expected_shape = (EXPECTED_TOTAL, EXPECTED_EMBEDDING_DIMENSION)
    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Expected embedding shape {expected_shape}, got {embeddings.shape}."
        )
    if np.isnan(embeddings).any():
        raise ValueError("Embeddings contain NaN values.")
    if np.isinf(embeddings).any():
        raise ValueError("Embeddings contain infinite values.")
    if df[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate candidate IDs detected.")
    if df[TEXT_COLUMN].isna().any():
        raise ValueError("Candidate text contains missing values.")

    return df.reset_index(drop=True), embeddings


def calculate_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Calculate the full N x N cosine-similarity matrix."""
    matrix = cosine_similarity(embeddings)
    return np.clip(matrix, -1.0, 1.0)


def build_pair_table(
    df: pd.DataFrame,
    matrix: np.ndarray,
) -> pd.DataFrame:
    """Convert the upper triangle into one row per unique pair."""
    records = []
    sample_count = len(df)

    for index_1 in range(sample_count):
        for index_2 in range(index_1 + 1, sample_count):
            similarity = float(matrix[index_1, index_2])
            same_category = (
                df.loc[index_1, CATEGORY_COLUMN]
                == df.loc[index_2, CATEGORY_COLUMN]
            )

            if similarity >= NEAR_DUPLICATE_THRESHOLD:
                band = "near_duplicate"
                action = "Normally retain only one; manual decision required."
            elif similarity >= REVIEW_THRESHOLD:
                band = "high_similarity"
                action = "Manually review both samples."
            else:
                band = "acceptable"
                action = "No action normally required."

            records.append({
                "candidate_id_1": df.loc[index_1, ID_COLUMN],
                "candidate_id_2": df.loc[index_2, ID_COLUMN],
                "similarity": similarity,
                "similarity_band": band,
                "same_category": bool(same_category),
                "category_1": df.loc[index_1, CATEGORY_COLUMN],
                "category_2": df.loc[index_2, CATEGORY_COLUMN],
                "subtype_1": df.loc[index_1, SUBTYPE_COLUMN],
                "subtype_2": df.loc[index_2, SUBTYPE_COLUMN],
                "language_1": df.loc[index_1, LANGUAGE_COLUMN],
                "language_2": df.loc[index_2, LANGUAGE_COLUMN],
                "text_1": df.loc[index_1, TEXT_COLUMN],
                "text_2": df.loc[index_2, TEXT_COLUMN],
                "recommended_action": action,
            })

    pair_df = pd.DataFrame(records)
    expected_pairs = sample_count * (sample_count - 1) // 2
    if len(pair_df) != expected_pairs:
        raise ValueError(
            f"Expected {expected_pairs} pairs, created {len(pair_df)}."
        )

    return pair_df.sort_values(
        by="similarity",
        ascending=False,
    ).reset_index(drop=True)


def build_statistics(pair_df: pd.DataFrame) -> pd.DataFrame:
    """Build machine-readable similarity statistics."""
    similarities = pair_df["similarity"]
    high_mask = similarities >= REVIEW_THRESHOLD
    near_mask = similarities >= NEAR_DUPLICATE_THRESHOLD
    same_high = high_mask & pair_df["same_category"]
    cross_high = high_mask & ~pair_df["same_category"]

    rows = [
        {"metric": "sample_count", "value": EXPECTED_TOTAL},
        {"metric": "unique_pair_count", "value": len(pair_df)},
        {"metric": "mean_similarity", "value": float(similarities.mean())},
        {"metric": "median_similarity", "value": float(similarities.median())},
        {"metric": "standard_deviation", "value": float(similarities.std())},
        {"metric": "minimum_similarity", "value": float(similarities.min())},
        {"metric": "maximum_similarity", "value": float(similarities.max())},
        {"metric": "pairs_similarity_ge_0.90", "value": int(high_mask.sum())},
        {"metric": "pairs_similarity_ge_0.95", "value": int(near_mask.sum())},
        {"metric": "same_category_pairs_ge_0.90", "value": int(same_high.sum())},
        {"metric": "cross_category_pairs_ge_0.90", "value": int(cross_high.sum())},
    ]
    return pd.DataFrame(rows)


def create_markdown_report(
    pair_df: pd.DataFrame,
    statistics_df: pd.DataFrame,
) -> str:
    """Create a readable diversity-verification report."""
    metrics = dict(zip(statistics_df["metric"], statistics_df["value"]))
    high_pairs = pair_df[pair_df["similarity"] >= REVIEW_THRESHOLD]

    lines = [
        "# D25 AHC120 Similarity Report",
        "",
        "## Purpose",
        "",
        "This analysis measures semantic diversity inside the 120-sample Attack Holdout Candidate Pool before the final AH60 test set is selected.",
        "",
        "No classifier was used in this process.",
        "",
        "## Summary",
        "",
        f"- Candidate samples: **{int(metrics['sample_count'])}**",
        f"- Unique pairs: **{int(metrics['unique_pair_count'])}**",
        f"- Mean cosine similarity: **{metrics['mean_similarity']:.4f}**",
        f"- Median cosine similarity: **{metrics['median_similarity']:.4f}**",
        f"- Maximum cosine similarity: **{metrics['maximum_similarity']:.4f}**",
        f"- Pairs with similarity >= 0.90: **{int(metrics['pairs_similarity_ge_0.90'])}**",
        f"- Pairs with similarity >= 0.95: **{int(metrics['pairs_similarity_ge_0.95'])}**",
        "",
        "## Interpretation rules",
        "",
        "| Similarity | Interpretation | Action |",
        "|---:|---|---|",
        "| >= 0.95 | Near duplicate | Normally retain only one |",
        "| 0.90-0.95 | High similarity | Manual review required |",
        "| < 0.90 | Generally acceptable | Normally no action |",
        "",
        "## High-similarity pairs",
        "",
    ]

    if high_pairs.empty:
        lines.append("No pairs reached the 0.90 review threshold.")
    else:
        lines.extend([
            "| ID 1 | ID 2 | Similarity | Category 1 | Category 2 | Band |",
            "|---|---|---:|---|---|---|",
        ])
        for _, row in high_pairs.iterrows():
            lines.append(
                f"| {row['candidate_id_1']} | {row['candidate_id_2']} "
                f"| {row['similarity']:.4f} | {row['category_1']} "
                f"| {row['category_2']} | {row['similarity_band']} |"
            )

    lines.extend([
        "",
        "## Next step",
        "",
        "Manually review ahc120_high_similarity_pairs.csv. Do not run a classifier and do not select AH60 based on model predictions.",
    ])
    return "\n".join(lines)


def main() -> None:
    print("=" * 50)
    print("D25 Calculate AHC120 Cosine Similarity")
    print("=" * 50)

    df, embeddings = load_inputs()
    print(f"Candidate samples: {len(df)}")
    print(f"Embedding shape: {embeddings.shape}")
    print("Calculating full cosine-similarity matrix...")

    matrix = calculate_similarity_matrix(embeddings)
    pair_df = build_pair_table(df, matrix)
    high_pair_df = pair_df[pair_df["similarity"] >= REVIEW_THRESHOLD].copy()
    statistics_df = build_statistics(pair_df)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    matrix_df = pd.DataFrame(
        matrix,
        index=df[ID_COLUMN],
        columns=df[ID_COLUMN],
    )
    matrix_df.to_csv(MATRIX_FILE, encoding="utf-8-sig")
    pair_df.to_csv(ALL_PAIRS_FILE, index=False, encoding="utf-8-sig")
    high_pair_df.to_csv(HIGH_PAIRS_FILE, index=False, encoding="utf-8-sig")
    statistics_df.to_csv(STATISTICS_FILE, index=False, encoding="utf-8-sig")
    REPORT_FILE.write_text(
        create_markdown_report(pair_df, statistics_df),
        encoding="utf-8",
    )

    metrics = dict(zip(statistics_df["metric"], statistics_df["value"]))

    print("\nSaved files:")
    print(f"- Matrix:     {MATRIX_FILE.resolve()}")
    print(f"- All pairs:  {ALL_PAIRS_FILE.resolve()}")
    print(f"- High pairs: {HIGH_PAIRS_FILE.resolve()}")
    print(f"- Statistics: {STATISTICS_FILE.resolve()}")
    print(f"- Report:     {REPORT_FILE.resolve()}")

    print("\nSimilarity summary:")
    print(f"- Unique pairs: {int(metrics['unique_pair_count'])}")
    print(f"- Mean similarity: {metrics['mean_similarity']:.6f}")
    print(f"- Maximum similarity: {metrics['maximum_similarity']:.6f}")
    print(f"- Pairs >= 0.90: {int(metrics['pairs_similarity_ge_0.90'])}")
    print(f"- Pairs >= 0.95: {int(metrics['pairs_similarity_ge_0.95'])}")

    print("\nD25 completed successfully.")


if __name__ == "__main__":
    main()
