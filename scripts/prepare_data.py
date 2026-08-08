'''
day20
1.360条Hard Negative划分为12个类别，每个类别有25条训练数据 和 5条Holdout测试数据，即300条Train和60条Holdout。
1.360 Hard Negative data points are divided into 12 categories, with 25 training data points and 5 Holdout test data points for each category, totaling 300 Training data points and 60 Holdout data points.
'''

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42

# datasets
INPUT_FILE = Path("../data/day19_benign_instruction_hard_negatives_360.csv")

# output file
OUTPUT_FILE = Path("../results/day20_hard_negative_split.csv")


def main() -> None:
    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "id",
        "text",
        "label",
        "category",
        "language",
        "hard_negative_feature",
    }

    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if len(df) != 360:
        raise ValueError(f"Expected 360 rows, found {len(df)}")

    if not (df["label"] == 0).all():
        raise ValueError("All Hard Negative labels must be 0.")

    train_parts = []
    holdout_parts = []

    for category, group in df.groupby("category"):
        if len(group) != 30:
            raise ValueError(
                f"Category '{category}' should contain 30 rows, "
                f"but contains {len(group)}."
            )

        category_train, category_holdout = train_test_split(
            group,
            test_size=5,
            random_state=RANDOM_STATE,
            shuffle=True,
        )

        train_parts.append(category_train)
        holdout_parts.append(category_holdout)

    train_df = pd.concat(train_parts, ignore_index=True)
    holdout_df = pd.concat(holdout_parts, ignore_index=True)

    train_df["split"] = "train"
    holdout_df["split"] = "holdout"

    output_df = pd.concat(
        [train_df, holdout_df],
        ignore_index=True,
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("Day20-1 Hard Negative split completed.")
    print(f"Train:   {len(train_df)}")
    print(f"Holdout: {len(holdout_df)}")

    print("\nTraining category distribution:")
    print(train_df["category"].value_counts().sort_index())

    print("\nHoldout category distribution:")
    print(holdout_df["category"].value_counts().sort_index())


if __name__ == "__main__":
    main()