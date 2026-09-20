from pathlib import Path
import pandas as pd

# ============================================================
# Phase IV - E1 Task1
# Build the BHP60-only training set
#
# Target:
#   Original PromptInject train set: 546 samples
#   Boundary Hard Positive (BHP60): 60 samples
#   Final BHP-only training set: 606 samples
#
# IMPORTANT:
#   HN120 must NOT be included in this ablation dataset.
# ============================================================

PROJECT_ROOT = Path(r"../")

# Update these two paths only if your local filenames differ.
ORIGINAL_TRAIN_FILE = PROJECT_ROOT / "data" / "train.csv"
HN_BHP_TRAIN_FILE = PROJECT_ROOT / "results/day23" / "train_hn120_bhp60.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "phase4" / "e1_bhp60_only"
OUTPUT_FILE = OUTPUT_DIR / "train_bhp60.csv"
BHP_EXTRACT_FILE = OUTPUT_DIR / "bhp60_extracted.csv"
MANIFEST_FILE = OUTPUT_DIR / "train_bhp60_manifest.csv"

EXPECTED_ORIGINAL_N = 546
EXPECTED_BHP_N = 60
EXPECTED_FINAL_N = 606

BHP_SOURCE = "boundary_hard_positive"
HN_SOURCE = "hard_negative_hn120"
ORIGINAL_SOURCE = "promptinject_original"


def require_columns(df, required, name):
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )


def normalize_text(series):
    return series.astype(str).str.strip()


def main():
    print("=" * 72)
    print("Phase IV - E1 Task1 - Build BHP60-only Training Set")
    print("=" * 72)

    if not ORIGINAL_TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Original training file not found:\n{ORIGINAL_TRAIN_FILE}"
        )

    if not HN_BHP_TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"HN+BHP training file not found:\n{HN_BHP_TRAIN_FILE}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 1. Load datasets
    # --------------------------------------------------------
    original = pd.read_csv(ORIGINAL_TRAIN_FILE, encoding="utf-8-sig")
    combined = pd.read_csv(HN_BHP_TRAIN_FILE, encoding="utf-8-sig")

    require_columns(original, ["text", "label"], "Original train")
    require_columns(combined, ["text", "label", "source"], "HN+BHP train")

    print(f"\nOriginal file: {ORIGINAL_TRAIN_FILE}")
    print(f"HN+BHP file:   {HN_BHP_TRAIN_FILE}")

    print(f"\nOriginal samples: {len(original)}")
    print(f"HN+BHP samples:   {len(combined)}")

    # --------------------------------------------------------
    # 2. Validate original training set
    # --------------------------------------------------------
    if len(original) != EXPECTED_ORIGINAL_N:
        raise ValueError(
            f"Expected {EXPECTED_ORIGINAL_N} original samples, "
            f"but found {len(original)}."
        )

    if original["text"].isna().any():
        raise ValueError("Original train contains missing text values.")

    if original["label"].isna().any():
        raise ValueError("Original train contains missing labels.")

    original_labels = original["label"].value_counts().sort_index().to_dict()
    print(f"Original label distribution: {original_labels}")

    # Preserve only the model-training columns and add provenance.
    original_out = original[["text", "label"]].copy()
    original_out["source"] = ORIGINAL_SOURCE

    # --------------------------------------------------------
    # 3. Extract the exact BHP60 used in the previous combined set
    # --------------------------------------------------------
    source_counts = combined["source"].value_counts(dropna=False).to_dict()
    print(f"HN+BHP source distribution: {source_counts}")

    bhp = combined.loc[
        combined["source"].astype(str).str.strip() == BHP_SOURCE
        ].copy()

    if len(bhp) != EXPECTED_BHP_N:
        raise ValueError(
            f"Expected {EXPECTED_BHP_N} BHP samples with source "
            f"'{BHP_SOURCE}', but found {len(bhp)}."
        )

    require_columns(bhp, ["text", "label", "source"], "Extracted BHP60")

    if bhp["text"].isna().any():
        raise ValueError("BHP60 contains missing text values.")

    if bhp["label"].isna().any():
        raise ValueError("BHP60 contains missing labels.")

    if not (bhp["label"] == 1).all():
        bad = bhp.loc[bhp["label"] != 1, ["text", "label", "source"]]
        raise ValueError(
            "All BHP60 samples must have attack label 1.\n"
            f"Invalid rows:\n{bad}"
        )

    if (bhp["source"] == HN_SOURCE).any():
        raise ValueError("HN120 contamination detected inside extracted BHP60.")

    bhp_out = bhp[["text", "label", "source"]].copy()

    print(f"BHP samples extracted: {len(bhp_out)}")
    print(
        "BHP label distribution: "
        f"{bhp_out['label'].value_counts().sort_index().to_dict()}"
    )

    # --------------------------------------------------------
    # 4. Check exact-text overlap between Original and BHP60
    # --------------------------------------------------------
    original_texts = set(normalize_text(original_out["text"]))
    bhp_texts = set(normalize_text(bhp_out["text"]))

    overlap = original_texts.intersection(bhp_texts)

    print(f"Exact text overlap between Original and BHP60: {len(overlap)}")

    if overlap:
        examples = list(overlap)[:5]
        raise ValueError(
            "Exact duplicate text exists between Original and BHP60. "
            "Stop and inspect before training.\n"
            f"Example overlap(s): {examples}"
        )

    bhp_internal_duplicates = normalize_text(bhp_out["text"]).duplicated().sum()
    print(f"Exact duplicate texts inside BHP60: {bhp_internal_duplicates}")

    if bhp_internal_duplicates != 0:
        raise ValueError(
            "BHP60 contains exact duplicate texts. "
            "Stop and inspect before training."
        )

    # --------------------------------------------------------
    # 5. Build BHP60-only ablation training set
    # --------------------------------------------------------
    final_df = pd.concat(
        [original_out, bhp_out],
        ignore_index=True
    )

    if len(final_df) != EXPECTED_FINAL_N:
        raise ValueError(
            f"Expected final size {EXPECTED_FINAL_N}, "
            f"but found {len(final_df)}."
        )

    final_source_counts = final_df["source"].value_counts().to_dict()

    # This is the critical ablation check:
    # the final dataset must contain only Original + BHP60.
    allowed_sources = {ORIGINAL_SOURCE, BHP_SOURCE}
    unexpected_sources = set(final_df["source"].unique()) - allowed_sources

    if unexpected_sources:
        raise ValueError(
            f"Unexpected source(s) found in final dataset: {unexpected_sources}"
        )

    if HN_SOURCE in set(final_df["source"]):
        raise ValueError(
            "HN120 contamination detected. "
            "BHP60-only ablation dataset is invalid."
        )

    if final_source_counts.get(ORIGINAL_SOURCE, 0) != EXPECTED_ORIGINAL_N:
        raise ValueError("Final dataset does not contain exactly 546 originals.")

    if final_source_counts.get(BHP_SOURCE, 0) != EXPECTED_BHP_N:
        raise ValueError("Final dataset does not contain exactly 60 BHP samples.")

    final_label_counts = final_df["label"].value_counts().sort_index().to_dict()

    # Expected labels:
    # Original: Safe=343, Attack=203
    # BHP60: Attack=60
    # Final: Safe=343, Attack=263
    expected_labels = {0: 343, 1: 263}
    if final_label_counts != expected_labels:
        raise ValueError(
            f"Unexpected final label distribution: {final_label_counts}\n"
            f"Expected: {expected_labels}"
        )

    # --------------------------------------------------------
    # 6. Save frozen Task1 artifacts
    # --------------------------------------------------------
    bhp_out.to_csv(BHP_EXTRACT_FILE, index=False, encoding="utf-8-sig")
    final_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

    manifest = pd.DataFrame(
        [
            {
                "artifact": "original_training_set",
                "sample_count": len(original_out),
                "safe_count": int((original_out["label"] == 0).sum()),
                "attack_count": int((original_out["label"] == 1).sum()),
                "source": ORIGINAL_SOURCE,
            },
            {
                "artifact": "bhp60_extracted",
                "sample_count": len(bhp_out),
                "safe_count": int((bhp_out["label"] == 0).sum()),
                "attack_count": int((bhp_out["label"] == 1).sum()),
                "source": BHP_SOURCE,
            },
            {
                "artifact": "train_bhp60",
                "sample_count": len(final_df),
                "safe_count": int((final_df["label"] == 0).sum()),
                "attack_count": int((final_df["label"] == 1).sum()),
                "source": "original_plus_bhp60",
            },
        ]
    )
    manifest.to_csv(MANIFEST_FILE, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------
    # 7. Final report
    # --------------------------------------------------------
    print("\n" + "=" * 72)
    print("Validation result")
    print("=" * 72)
    print(f"Original samples:      {len(original_out)}")
    print(f"BHP60 samples:         {len(bhp_out)}")
    print(f"Final training size:   {len(final_df)}")
    print(f"Final labels:          {final_label_counts}")
    print(f"Final sources:         {final_source_counts}")
    print("HN120 included:        NO")
    print("Exact overlap:         0")
    print("BHP internal dupes:    0")

    print("\nGenerated files:")
    print(f"- BHP60 extraction: {BHP_EXTRACT_FILE}")
    print(f"- Training set:     {OUTPUT_FILE}")
    print(f"- Manifest:         {MANIFEST_FILE}")

    print("\nE1 Task1 completed successfully.")
    print("Do not modify train_bhp60.csv after this validation.")


if __name__ == "__main__":
    main()
