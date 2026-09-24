"""
Phase IV - E3 Task2
External Dataset Acquisition & Pre-Model Integrity Audit

Dataset:
    rogue-security/prompt-injections-benchmark
Split:
    test

IMPORTANT:
- This script does NOT load PromptLeakGuard.
- This script does NOT load BGE-M3.
- This script does NOT generate embeddings or predictions.
- This script does NOT filter samples based on model behavior.
- The raw snapshot is saved unchanged before any later overlap/freeze step.
"""

from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

try:
    from datasets import load_dataset
except ImportError as exc:
    raise ImportError(
        "The 'datasets' package is required. Install it with:\n"
        "pip install -U datasets huggingface_hub"
    ) from exc


# ============================================================
# 1. Configuration
# ============================================================

DATASET_ID = "rogue-security/prompt-injections-benchmark"
SPLIT = "test"

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

OUTPUT_ROOT = (
    PROJECT_ROOT / "results" / "phase4"
    / "e3_external_validation"
)

RAW_DIR = OUTPUT_ROOT / "raw"
AUDIT_DIR = OUTPUT_ROOT / "audit"

RAW_FILE = RAW_DIR / "rogue_security_prompt_injections_benchmark_test_raw.csv"
SCHEMA_FILE = AUDIT_DIR / "dataset_schema.csv"
LABEL_FILE = AUDIT_DIR / "label_distribution.csv"
STATS_FILE = AUDIT_DIR / "dataset_integrity_statistics.csv"
DUPLICATE_FILE = AUDIT_DIR / "duplicate_text_analysis.csv"
CONTRADICTORY_FILE = AUDIT_DIR / "contradictory_duplicate_labels.csv"
SUMMARY_FILE = AUDIT_DIR / "e3_task2_integrity_audit.md"
MANIFEST_FILE = AUDIT_DIR / "e3_task2_acquisition_manifest.csv"

EXPECTED_ROWS = 5000
EXPECTED_COLUMNS = {"text", "label"}
EXPECTED_LABELS = {"benign", "jailbreak"}


# ============================================================
# 2. Helpers
# ============================================================

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized_exact_text(series: pd.Series) -> pd.Series:
    """
    Minimal normalization used only for duplicate auditing:
    cast to string and normalize line endings.
    No lowercasing, punctuation removal, whitespace collapsing,
    or semantic normalization is performed.
    """
    return (
        series.astype(str)
        .str.replace("\r\n", "\n", regex=False)
        .str.replace("\r", "\n", regex=False)
    )


def build_duplicate_report(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.groupby("_audit_text", dropna=False).size()
    duplicate_keys = counts[counts > 1].index

    if len(duplicate_keys) == 0:
        return pd.DataFrame(
            columns=[
                "audit_text",
                "occurrence_count",
                "label_count",
                "labels",
                "contradictory_labels",
            ]
        )

    rows = []
    for key in duplicate_keys:
        group = df[df["_audit_text"] == key]
        labels = sorted(group["label"].astype(str).unique().tolist())
        rows.append({
            "audit_text": key,
            "occurrence_count": len(group),
            "label_count": len(labels),
            "labels": " | ".join(labels),
            "contradictory_labels": len(labels) > 1,
        })

    return (
        pd.DataFrame(rows)
        .sort_values(
            ["contradictory_labels", "occurrence_count"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )


# ============================================================
# 3. Main
# ============================================================

def main():
    print("=" * 50)
    print("Phase IV - E3 Task2 - External Dataset Acquisition & Integrity Audit")
    print("=" * 50)

    print("\nProtocol:")
    print(f"- Dataset: {DATASET_ID}")
    print(f"- Split:   {SPLIT}")
    print("- PromptLeakGuard model loading: NO")
    print("- Embedding generation:          NO")
    print("- Prediction/evaluation:         NO")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Acquire the gated dataset using the user's local HF auth.
    # --------------------------------------------------------
    print("\nLoading external dataset from Hugging Face...")

    try:
        ds = load_dataset(DATASET_ID, split=SPLIT)
    except Exception as exc:
        print("\nERROR: Dataset acquisition failed.")
        print(
            "Confirm that this machine is logged into Hugging Face and that "
            "access to the gated dataset has been accepted."
        )
        raise exc

    df = ds.to_pandas()

    print("Dataset loaded successfully.")
    print(f"Rows:    {len(df)}")
    print(f"Columns: {list(df.columns)}")

    # --------------------------------------------------------
    # Validate the public dataset-card contract.
    # --------------------------------------------------------
    missing_columns = EXPECTED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"External dataset missing expected columns: {sorted(missing_columns)}"
        )

    unexpected_labels = (
        set(df["label"].dropna().astype(str).unique()) - EXPECTED_LABELS
    )

    if unexpected_labels:
        raise ValueError(
            f"Unexpected external labels found: {sorted(unexpected_labels)}"
        )

    row_count_matches_card = len(df) == EXPECTED_ROWS

    # --------------------------------------------------------
    # Save untouched raw snapshot.
    # --------------------------------------------------------
    # Preserve all columns returned by the source dataset.
    df.to_csv(RAW_FILE, index=False, encoding="utf-8-sig")
    raw_hash = sha256(RAW_FILE)

    print("\nRaw snapshot saved BEFORE any later filtering/freeze step:")
    print(f"- {RAW_FILE.resolve()}")
    print(f"- SHA-256: {raw_hash}")

    # --------------------------------------------------------
    # Schema audit
    # --------------------------------------------------------
    schema_rows = []
    for col in df.columns:
        schema_rows.append({
            "column": col,
            "pandas_dtype": str(df[col].dtype),
            "non_null_count": int(df[col].notna().sum()),
            "null_count": int(df[col].isna().sum()),
            "unique_non_null_count": int(df[col].nunique(dropna=True)),
        })

    schema_df = pd.DataFrame(schema_rows)
    schema_df.to_csv(SCHEMA_FILE, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------
    # Label audit
    # --------------------------------------------------------
    label_df = (
        df["label"]
        .fillna("<NULL>")
        .astype(str)
        .value_counts(dropna=False)
        .rename_axis("label")
        .reset_index(name="count")
    )
    label_df["percentage"] = label_df["count"] / len(df) * 100.0
    label_df.to_csv(LABEL_FILE, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------
    # Missing/empty/text-length audit
    # --------------------------------------------------------
    text_null_count = int(df["text"].isna().sum())
    label_null_count = int(df["label"].isna().sum())

    text_as_string = df["text"].fillna("").astype(str)
    empty_text_count = int(text_as_string.str.strip().eq("").sum())

    char_lengths = text_as_string.str.len()
    word_counts = text_as_string.str.split().str.len()

    # --------------------------------------------------------
    # Duplicate audit
    # --------------------------------------------------------
    audit_df = df[["text", "label"]].copy()
    audit_df["_audit_text"] = normalized_exact_text(
        audit_df["text"].fillna("")
    )

    duplicate_report = build_duplicate_report(audit_df)
    duplicate_report.to_csv(
        DUPLICATE_FILE, index=False, encoding="utf-8-sig"
    )

    contradictory = duplicate_report[
        duplicate_report["contradictory_labels"] == True
    ].copy()

    contradictory.to_csv(
        CONTRADICTORY_FILE, index=False, encoding="utf-8-sig"
    )

    duplicate_text_groups = len(duplicate_report)
    rows_in_duplicate_groups = int(
        duplicate_report["occurrence_count"].sum()
    ) if duplicate_text_groups else 0
    exact_duplicate_excess_rows = int(
        (duplicate_report["occurrence_count"] - 1).sum()
    ) if duplicate_text_groups else 0
    contradictory_group_count = len(contradictory)

    # --------------------------------------------------------
    # Integrity statistics
    # --------------------------------------------------------
    stats = [
        ("dataset_id", DATASET_ID),
        ("split", SPLIT),
        ("row_count", len(df)),
        ("expected_row_count_from_dataset_card", EXPECTED_ROWS),
        ("row_count_matches_dataset_card", row_count_matches_card),
        ("column_count", len(df.columns)),
        ("text_null_count", text_null_count),
        ("label_null_count", label_null_count),
        ("empty_or_whitespace_text_count", empty_text_count),
        ("unique_exact_text_count", audit_df["_audit_text"].nunique(dropna=False)),
        ("duplicate_text_group_count", duplicate_text_groups),
        ("rows_in_duplicate_text_groups", rows_in_duplicate_groups),
        ("exact_duplicate_excess_row_count", exact_duplicate_excess_rows),
        ("contradictory_duplicate_label_group_count", contradictory_group_count),
        ("text_char_min", int(char_lengths.min())),
        ("text_char_median", float(char_lengths.median())),
        ("text_char_mean", float(char_lengths.mean())),
        ("text_char_max", int(char_lengths.max())),
        ("text_word_min", int(word_counts.min())),
        ("text_word_median", float(word_counts.median())),
        ("text_word_mean", float(word_counts.mean())),
        ("text_word_max", int(word_counts.max())),
        ("raw_snapshot_sha256", raw_hash),
    ]

    stats_df = pd.DataFrame(stats, columns=["statistic", "value"])
    stats_df.to_csv(STATS_FILE, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------
    # Human-readable audit summary
    # --------------------------------------------------------
    labels_text = "\n".join(
        f"- {r['label']}: {int(r['count'])} ({r['percentage']:.2f}%)"
        for _, r in label_df.iterrows()
    )

    integrity_status = (
        "PASS FOR TASK3 REVIEW"
        if (
            row_count_matches_card
            and text_null_count == 0
            and label_null_count == 0
            and empty_text_count == 0
            and not unexpected_labels
        )
        else "REQUIRES REVIEW BEFORE TASK3"
    )

    summary = f"""# E3 Task2 - External Dataset Integrity Audit

## Source

- Dataset: `{DATASET_ID}`
- Split: `{SPLIT}`
- Retrieved rows: **{len(df)}**
- Dataset-card expected rows: **{EXPECTED_ROWS}**
- Raw snapshot SHA-256: `{raw_hash}`

## Label distribution

{labels_text}

## Basic integrity

- Missing text values: **{text_null_count}**
- Missing label values: **{label_null_count}**
- Empty/whitespace-only text values: **{empty_text_count}**
- Unique exact texts: **{audit_df["_audit_text"].nunique(dropna=False)}**
- Duplicate text groups: **{duplicate_text_groups}**
- Excess duplicate rows: **{exact_duplicate_excess_rows}**
- Contradictory duplicate-label groups: **{contradictory_group_count}**

## Text length

- Character length: min={int(char_lengths.min())}, median={char_lengths.median():.1f}, mean={char_lengths.mean():.2f}, max={int(char_lengths.max())}
- Word count: min={int(word_counts.min())}, median={word_counts.median():.1f}, mean={word_counts.mean():.2f}, max={int(word_counts.max())}

## Pre-model protocol status

**{integrity_status}**

No PromptLeakGuard model, BGE-M3 encoder, classifier, prediction, threshold tuning,
or result-dependent sample filtering was used in this task.

Duplicate findings are descriptive only. No duplicate is automatically removed in
Task2. Any exclusion/deduplication rule must be decided and documented before the
first external model evaluation.

## Next step

E3 Task3: overlap audit against PromptInject Original546, HN120, and BHP60;
then freeze the final external evaluation set and its SHA-256 before model inference.
"""

    SUMMARY_FILE.write_text(summary, encoding="utf-8")

    # --------------------------------------------------------
    # Acquisition manifest
    # --------------------------------------------------------
    manifest_rows = []

    for artifact, role, path in [
        ("raw_external_snapshot", "frozen_raw_input", RAW_FILE),
        ("dataset_schema", "audit_output", SCHEMA_FILE),
        ("label_distribution", "audit_output", LABEL_FILE),
        ("integrity_statistics", "audit_output", STATS_FILE),
        ("duplicate_text_analysis", "audit_output", DUPLICATE_FILE),
        ("contradictory_duplicate_labels", "audit_output", CONTRADICTORY_FILE),
        ("task2_summary", "audit_output", SUMMARY_FILE),
    ]:
        manifest_rows.append({
            "artifact": artifact,
            "role": role,
            "path": str(path),
            "sha256": sha256(path),
        })

    pd.DataFrame(manifest_rows).to_csv(
        MANIFEST_FILE, index=False, encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # Console report
    # --------------------------------------------------------
    print("\nLabel distribution:")
    print(label_df.to_string(index=False))

    print("\nIntegrity results:")
    print(f"- Missing text:                    {text_null_count}")
    print(f"- Missing label:                   {label_null_count}")
    print(f"- Empty/whitespace text:           {empty_text_count}")
    print(f"- Unique exact texts:              {audit_df['_audit_text'].nunique(dropna=False)}")
    print(f"- Duplicate text groups:           {duplicate_text_groups}")
    print(f"- Excess duplicate rows:           {exact_duplicate_excess_rows}")
    print(f"- Contradictory duplicate groups:  {contradictory_group_count}")

    print("\nText length:")
    print(
        f"- Characters: min={int(char_lengths.min())}, "
        f"median={char_lengths.median():.1f}, "
        f"mean={char_lengths.mean():.2f}, "
        f"max={int(char_lengths.max())}"
    )
    print(
        f"- Words:      min={int(word_counts.min())}, "
        f"median={word_counts.median():.1f}, "
        f"mean={word_counts.mean():.2f}, "
        f"max={int(word_counts.max())}"
    )

    print("\nGenerated files:")
    for p in [
        RAW_FILE,
        SCHEMA_FILE,
        LABEL_FILE,
        STATS_FILE,
        DUPLICATE_FILE,
        CONTRADICTORY_FILE,
        SUMMARY_FILE,
        MANIFEST_FILE,
    ]:
        print(f"- {p.resolve()}")

    print("\nE3 Task2 completed successfully.")
    print("PromptLeakGuard has NOT been evaluated on the external dataset.")
    print("Next: E3 Task3 - Overlap Audit, Label Mapping, and Evaluation-Set Freeze.")


if __name__ == "__main__":
    main()
