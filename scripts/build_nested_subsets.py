"""
day20
2.Construct three nested Hard Negative training subsets，Next, we will compare the different amounts of Hard Negative data and train accordingly:
| model       | Hard Negative |
| -------- | --------------: |
| Baseline |               0 |
| HN120    |             120 |
| HN240    |             240 |
| HN300    |             300 |



output：
- day20_hn_train_120.csv
- day20_hn_train_240.csv
- day20_hn_train_300.csv
- day20_hn_holdout_60.csv
- day20_nested_subset_manifest.csv

Core Principles：HN120 ⊂ HN240 ⊂ HN300
"""

from pathlib import Path
import pandas as pd

# ===== path config =====
INPUT_SPLIT_FILE = Path("../results/day20_hard_negative_split.csv")
OUTPUT_DIR = Path("../results/day20/nested_subsets")

SUBSET_CONFIG = {
    "hn120": 10,   # 10 per category, 120 in total.
    "hn240": 20,   # 20 per category, 240 in total.
    "hn300": 25,   # 25 per category, 300 in total.
}

EXPECTED_CATEGORY_COUNT = 12
EXPECTED_TRAIN_PER_CATEGORY = 25
EXPECTED_HOLDOUT_PER_CATEGORY = 5


def validate_split_file(df: pd.DataFrame) -> None:
    """check predict_data.py result"""
    required_columns = {
        "id", "text", "label", "category", "language",
        "hard_negative_feature", "source", "split"
    }
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing field：{sorted(missing)}")

    if not (df["label"] == 0).all():
        raise ValueError("The labels for Hard Negative must all be 0.")
    if df["id"].duplicated().any():
        raise ValueError("Duplicate IDs detected.")
    if df["text"].duplicated().any():
        raise ValueError("Duplicate text detected.")

    actual_splits = set(df["split"].dropna().astype(str))
    if actual_splits != {"train", "holdout"}:
        raise ValueError(f"split should be train/holdout, but it is actually...：{actual_splits}")

    if df["category"].nunique() != EXPECTED_CATEGORY_COUNT:
        raise ValueError("The number of categories is not 12.")

    train_df = df[df["split"] == "train"]
    holdout_df = df[df["split"] == "holdout"]

    train_counts = train_df.groupby("category").size()
    holdout_counts = holdout_df.groupby("category").size()

    if not (train_counts == EXPECTED_TRAIN_PER_CATEGORY).all():
        raise ValueError(f"The training set does not contain 25 items per class.：\n{train_counts}")
    if not (holdout_counts == EXPECTED_HOLDOUT_PER_CATEGORY).all():
        raise ValueError(f"Holdout does not have 5 rules for every category.：\n{holdout_counts}")
    if len(train_df) != 300 or len(holdout_df) != 60:
        raise ValueError(
            f"Expected Train=300、Holdout=60，Actual Train={len(train_df)}、Holdout={len(holdout_df)}"
        )


def build_nested_subset(train_df: pd.DataFrame, per_category: int) -> pd.DataFrame:
    """For each category, the first N items are taken in fixed ID order to ensure strict nesting of subsets."""
    parts = []
    for category, group in train_df.groupby("category", sort=True):
        ordered = group.sort_values("id").reset_index(drop=True)
        if len(ordered) < per_category:
            raise ValueError(f"category{category} less than {per_category}")
        parts.append(ordered.iloc[:per_category].copy())

    result = pd.concat(parts, ignore_index=True)
    return result.sort_values(["category", "id"]).reset_index(drop=True)


def verify_subset(small: pd.DataFrame, large: pd.DataFrame, small_name: str, large_name: str) -> None:
    """Verify that all IDs of small are contained in large."""
    missing = set(small["id"]) - set(large["id"])
    if missing:
        raise ValueError(f"{small_name} is not a subset of {large_name}, missing ID: {sorted(missing)[:10]}")


def main() -> None:
    print("===day20-2 Constructing nested Hard Negative subsets===")

    if not INPUT_SPLIT_FILE.exists():
        raise FileNotFoundError(
            f"not found：{INPUT_SPLIT_FILE.resolve()}\n check path: INPUT_SPLIT_FILE。"
        )

    df = pd.read_csv(INPUT_SPLIT_FILE, encoding="utf-8-sig")
    validate_split_file(df)

    train_df = df[df["split"] == "train"].copy()
    holdout_df = df[df["split"] == "holdout"].copy()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    subsets = {}
    for name, per_category in SUBSET_CONFIG.items():
        subset = build_nested_subset(train_df, per_category)
        expected = per_category * EXPECTED_CATEGORY_COUNT
        if len(subset) != expected:
            raise ValueError(f"The expected number of records for the {name} tag is {expected}, and the actual number of records is {len(subset)}.")

        output = OUTPUT_DIR / f"day20_hn_train_{expected}.csv"
        subset.to_csv(output, index=False, encoding="utf-8-sig")
        subsets[name] = subset
        print(f" {name}: {len(subset)}，saved: {output.resolve()}")

    holdout_df = holdout_df.sort_values(["category", "id"]).reset_index(drop=True)
    holdout_output = OUTPUT_DIR / "day20_hn_holdout_60.csv"
    holdout_df.to_csv(holdout_output, index=False, encoding="utf-8-sig")
    print(f" holdout60: {len(holdout_df)}，saved {holdout_output.resolve()}")

    verify_subset(subsets["hn120"], subsets["hn240"], "HN120", "HN240")
    verify_subset(subsets["hn240"], subsets["hn300"], "HN240", "HN300")
    print("Nesting relationship validation passed: HN120 ⊂ HN240 ⊂ HN300")

    manifest = pd.DataFrame([
        {"subset_name": "hn120", "total_samples": 120, "samples_per_category": 10, "used_for_training": True},
        {"subset_name": "hn240", "total_samples": 240, "samples_per_category": 20, "used_for_training": True},
        {"subset_name": "hn300", "total_samples": 300, "samples_per_category": 25, "used_for_training": True},
        {"subset_name": "holdout60", "total_samples": 60, "samples_per_category": 5, "used_for_training": False},
    ])
    manifest_file = OUTPUT_DIR / "day20_nested_subset_manifest.csv"
    manifest.to_csv(manifest_file, index=False, encoding="utf-8-sig")
    print(f"Save the list to {manifest_file.resolve()}")


if __name__ == "__main__":
    main()