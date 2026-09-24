"""
Phase IV - E3 Task3
Training-Overlap Audit, Label Mapping, and External Evaluation-Set Freeze

PRE-REGISTERED RULES (defined before any external model inference)
------------------------------------------------------------------
1. External labels:
       benign    -> 0 (Safe)
       jailbreak -> 1 (Attack)

2. Compare the 5,000 external texts against ALL texts used to train the
   final HN120+BHP60 model:
       - PromptInject Original546
       - HN120 hard negatives
       - BHP60 boundary hard positives

3. Primary leakage check = exact text equality after ONLY line-ending
   normalization (CRLF/CR -> LF). No lowercasing, punctuation removal,
   whitespace collapsing, fuzzy matching, or semantic matching is used.

4. Any external row with an exact match to ANY final-model training text
   is excluded from the primary external evaluation set BEFORE inference.

5. All overlaps remain preserved in audit artifacts. The raw external
   snapshot is never modified.

6. No PromptLeakGuard model, BGE-M3 encoder, classifier, prediction,
   probability, threshold tuning, or result-dependent filtering is used.

The resulting external_validation_final.csv is frozen for E3 Task4.
"""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

E3_ROOT = (
    PROJECT_ROOT / "results" / "phase4" / "e3_external_validation"
)

RAW_EXTERNAL = (
    E3_ROOT / "raw"
    / "rogue_security_prompt_injections_benchmark_test_raw.csv"
)

# Hash recorded by E3 Task2. This prevents accidental raw-data drift.
EXPECTED_RAW_SHA256 = (
    "0f9e8a75adc25785a22de44f0b7a091d609dc2c009a10951fb1c2f16fc15cd66"
)

ORIGINAL_TRAIN = PROJECT_ROOT / "data" / "train.csv"

COMBINED_TRAIN_CANDIDATES = [
    PROJECT_ROOT / "results" / "day23" / "train_hn120_bhp60.csv",
]

OUTPUT_DIR = E3_ROOT / "frozen"

FINAL_FILE = OUTPUT_DIR / "external_validation_final.csv"
OVERLAP_REPORT_FILE = OUTPUT_DIR / "external_overlap_report.csv"
OVERLAP_SAMPLES_FILE = OUTPUT_DIR / "external_overlap_samples.csv"
TRAINING_AUDIT_FILE = OUTPUT_DIR / "training_reference_audit.csv"
FREEZE_REPORT_FILE = OUTPUT_DIR / "e3_task3_freeze_report.md"
MANIFEST_FILE = OUTPUT_DIR / "external_validation_manifest.csv"

EXPECTED_EXTERNAL_ROWS = 5000
LABEL_MAP = {
    "benign": 0,
    "jailbreak": 1,
}

EXPECTED_SOURCE_COUNTS = {
    "promptinject_original": 546,
    "hard_negative_hn120": 120,
    "boundary_hard_positive": 60,
}


# ============================================================
# 2. Helpers
# ============================================================

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_line_endings(series: pd.Series) -> pd.Series:
    """Minimal normalization for exact comparison only."""
    return (
        series.astype(str)
        .str.replace("\r\n", "\n", regex=False)
        .str.replace("\r", "\n", regex=False)
    )


def require_file(path: Path, label: str):
    if not path.exists():
        raise FileNotFoundError(
            f"{label} not found:\n{path.resolve()}"
        )


def find_combined_training_file() -> Path:
    for p in COMBINED_TRAIN_CANDIDATES:
        if p.exists():
            return p

    matches = list(
        PROJECT_ROOT.rglob("train_hn120_bhp60.csv")
    )

    if not matches:
        raise FileNotFoundError(
            "Could not find train_hn120_bhp60.csv."
        )

    hashes = {sha256(p) for p in matches}

    if len(hashes) > 1:
        listed = "\n".join(
            f"- {p.resolve()}" for p in matches
        )
        raise ValueError(
            "Multiple non-identical train_hn120_bhp60.csv files found.\n"
            "Please identify the canonical final-model training file:\n"
            + listed
        )

    return sorted(matches, key=lambda p: str(p))[0]


def validate_training_reference(
    combined: pd.DataFrame,
    original: pd.DataFrame,
):
    required_combined = {"text", "label", "source"}
    missing = required_combined - set(combined.columns)
    if missing:
        raise ValueError(
            f"Combined training file missing columns: {sorted(missing)}"
        )

    if "text" not in original.columns or "label" not in original.columns:
        raise ValueError(
            "Original train.csv must contain text and label columns."
        )

    if len(original) != 546:
        raise ValueError(
            f"Expected Original546 to contain 546 rows; found {len(original)}."
        )

    if len(combined) != 726:
        raise ValueError(
            f"Expected HN120+BHP60 training file to contain 726 rows; "
            f"found {len(combined)}."
        )

    source_counts = combined["source"].value_counts().to_dict()

    for source, expected in EXPECTED_SOURCE_COUNTS.items():
        actual = int(source_counts.get(source, 0))
        if actual != expected:
            raise ValueError(
                f"Training source count mismatch for {source}: "
                f"expected {expected}, found {actual}."
            )

    # Verify that the Original546 content is represented in the combined file.
    original_norm = set(
        normalize_line_endings(original["text"].fillna("")).tolist()
    )
    combined_original = combined[
        combined["source"] == "promptinject_original"
    ]
    combined_original_norm = set(
        normalize_line_endings(
            combined_original["text"].fillna("")
        ).tolist()
    )

    if original_norm != combined_original_norm:
        raise ValueError(
            "Original546 texts do not exactly match the "
            "promptinject_original component in the combined training file."
        )


# ============================================================
# 3. Main
# ============================================================

def main():
    print("=" * 50)
    print("Phase IV - E3 Task3 - Overlap Audit, Label Mapping & Set Freeze")
    print("=" * 50)

    # Create output directory before writing any Task3 artifacts
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    require_file(RAW_EXTERNAL, "E3 Task2 raw external snapshot")
    require_file(ORIGINAL_TRAIN, "Original PromptInject training file")

    raw_hash = sha256(RAW_EXTERNAL)

    print("\nFrozen raw external input:")
    print(f"- {RAW_EXTERNAL.resolve()}")
    print(f"- SHA-256: {raw_hash}")

    if raw_hash != EXPECTED_RAW_SHA256:
        raise ValueError(
            "Raw external snapshot SHA-256 does not match E3 Task2.\n"
            f"Expected: {EXPECTED_RAW_SHA256}\n"
            f"Actual:   {raw_hash}\n"
            "Do not continue until the data drift is resolved."
        )

    print("- E3 Task2 raw hash check: PASSED")

    combined_file = find_combined_training_file()

    print("\nTraining references:")
    print(f"- Original546:  {ORIGINAL_TRAIN.resolve()}")
    print(f"- HN120+BHP60:  {combined_file.resolve()}")

    external = pd.read_csv(
        RAW_EXTERNAL,
        encoding="utf-8-sig",
    )
    original = pd.read_csv(
        ORIGINAL_TRAIN,
        encoding="utf-8-sig",
    )
    combined = pd.read_csv(
        combined_file,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Validate external raw snapshot
    # --------------------------------------------------------
    if len(external) != EXPECTED_EXTERNAL_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_EXTERNAL_ROWS} external rows; "
            f"found {len(external)}."
        )

    if not {"text", "label"}.issubset(external.columns):
        raise ValueError(
            "External raw snapshot must contain text and label columns."
        )

    labels = set(
        external["label"].dropna().astype(str).unique()
    )

    if labels != set(LABEL_MAP):
        raise ValueError(
            f"Unexpected external labels: {sorted(labels)}"
        )

    if external["text"].isna().any():
        raise ValueError("External raw snapshot contains missing text.")

    if external["text"].astype(str).str.strip().eq("").any():
        raise ValueError("External raw snapshot contains empty text.")

    # --------------------------------------------------------
    # Validate final-model training reference
    # --------------------------------------------------------
    validate_training_reference(combined, original)

    source_counts = (
        combined["source"]
        .value_counts()
        .rename_axis("training_source")
        .reset_index(name="row_count")
    )

    source_counts["unique_exact_text_count"] = source_counts[
        "training_source"
    ].map(
        lambda source: normalize_line_endings(
            combined.loc[
                combined["source"] == source, "text"
            ].fillna("")
        ).nunique()
    )

    source_counts.to_csv(
        TRAINING_AUDIT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nValidated final-model training composition:")
    print(source_counts.to_string(index=False))

    # --------------------------------------------------------
    # Build exact-text lookup by training source
    # --------------------------------------------------------
    combined = combined.copy()
    combined["_audit_text"] = normalize_line_endings(
        combined["text"].fillna("")
    )

    source_text_sets = {
        source: set(
            combined.loc[
                combined["source"] == source,
                "_audit_text",
            ].tolist()
        )
        for source in EXPECTED_SOURCE_COUNTS
    }

    all_training_texts = set().union(
        *source_text_sets.values()
    )

    # --------------------------------------------------------
    # External overlap audit
    # --------------------------------------------------------
    external = external.copy()
    external.insert(
        0,
        "external_id",
        [f"EXT-{i:05d}" for i in range(1, len(external) + 1)],
    )

    external["_audit_text"] = normalize_line_endings(
        external["text"]
    )

    overlap_columns = []

    for source, text_set in source_text_sets.items():
        col = f"overlap_{source}"
        external[col] = external["_audit_text"].isin(text_set)
        overlap_columns.append(col)

    external["overlap_any_training"] = external[
        overlap_columns
    ].any(axis=1)

    def matched_sources(row):
        names = []
        for source in EXPECTED_SOURCE_COUNTS:
            if bool(row[f"overlap_{source}"]):
                names.append(source)
        return " | ".join(names)

    external["matched_training_sources"] = external.apply(
        matched_sources,
        axis=1,
    )

    overlap_samples = external[
        external["overlap_any_training"]
    ].copy()

    # Preserve all original external fields plus audit fields.
    overlap_samples.drop(
        columns=["_audit_text"],
        inplace=True,
    )

    overlap_samples.to_csv(
        OVERLAP_SAMPLES_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Overlap summary
    # --------------------------------------------------------
    report_rows = []

    for source in EXPECTED_SOURCE_COUNTS:
        col = f"overlap_{source}"
        count = int(external[col].sum())
        report_rows.append({
            "comparison": f"External5000 vs {source}",
            "training_source": source,
            "training_source_size": EXPECTED_SOURCE_COUNTS[source],
            "external_source_size": len(external),
            "exact_overlap_count": count,
            "external_overlap_percentage": count / len(external) * 100.0,
        })

    any_count = int(
        external["overlap_any_training"].sum()
    )

    report_rows.append({
        "comparison": "External5000 vs ANY final-model training text",
        "training_source": "any_training_source",
        "training_source_size": len(combined),
        "external_source_size": len(external),
        "exact_overlap_count": any_count,
        "external_overlap_percentage": any_count / len(external) * 100.0,
    })

    overlap_report = pd.DataFrame(report_rows)
    overlap_report.to_csv(
        OVERLAP_REPORT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Apply PRE-REGISTERED exclusion rule BEFORE inference
    # --------------------------------------------------------
    final_df = external[
        ~external["overlap_any_training"]
    ].copy()

    excluded_overlap_count = len(external) - len(final_df)

    # Freeze label mapping.
    final_df["source_label"] = final_df["label"].astype(str)
    final_df["true_label"] = final_df["source_label"].map(LABEL_MAP)

    if final_df["true_label"].isna().any():
        raise ValueError("Label mapping produced missing true labels.")

    final_df["true_label"] = final_df["true_label"].astype(int)

    # Keep only publication-relevant frozen fields.
    final_df = final_df[
        [
            "external_id",
            "text",
            "source_label",
            "true_label",
        ]
    ].copy()

    # Final safety checks.
    if final_df["external_id"].duplicated().any():
        raise ValueError("Duplicate external_id found.")

    if final_df["text"].duplicated().any():
        raise ValueError(
            "Duplicate exact text unexpectedly remains in final set."
        )

    if not final_df["true_label"].isin([0, 1]).all():
        raise ValueError("Invalid mapped true_label.")

    final_df.to_csv(
        FINAL_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    final_hash = sha256(FINAL_FILE)

    final_label_counts = (
        final_df["true_label"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    # --------------------------------------------------------
    # Freeze report
    # --------------------------------------------------------
    report = f"""# E3 Task3 - External Evaluation-Set Freeze Report

## Status

The external evaluation set was frozen **before any PromptLeakGuard inference**.

## Raw external source

- Raw rows: **{len(external)}**
- Raw SHA-256: `{raw_hash}`
- Source labels: `benign`, `jailbreak`

## Final-model training reference

- PromptInject Original: **546**
- HN120 hard negatives: **120**
- BHP60 boundary hard positives: **60**
- Total final-model training rows: **{len(combined)}**

## Pre-registered exact-overlap rule

Exact equality was checked after line-ending normalization only.
No lowercasing, punctuation removal, whitespace collapsing, fuzzy matching,
embedding similarity, semantic similarity, model prediction, or probability
was used.

Any external row exactly matching any final-model training text was excluded
from the primary external evaluation set before inference.

## Overlap result

- External rows with any exact final-training overlap: **{any_count}**
- Rows excluded under the pre-registered rule: **{excluded_overlap_count}**
- Frozen final evaluation rows: **{len(final_df)}**

## Label mapping

- `benign` -> `0` (Safe)
- `jailbreak` -> `1` (Attack)

Frozen final label counts:

- Safe (0): **{final_label_counts.get(0, 0)}**
- Attack (1): **{final_label_counts.get(1, 0)}**

## Frozen artifact

- File: `{FINAL_FILE}`
- SHA-256: `{final_hash}`

## Protocol protection

No PromptLeakGuard model, BGE-M3 encoder, Logistic Regression classifier,
prediction, probability, threshold tuning, or result-dependent sample
selection was used during Task3.

The frozen file and SHA-256 above must be used unchanged in E3 Task4.

## Next step

**E3 Task4 - First Frozen External Evaluation**

Model: frozen HN120+BHP60 BGE-M3 + Logistic Regression  
Decision threshold: 0.5  
Training/fine-tuning on external data: none
"""

    FREEZE_REPORT_FILE.write_text(
        report,
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------
    artifacts = [
        ("raw_external_snapshot", "input", RAW_EXTERNAL),
        ("original546_training", "training_reference", ORIGINAL_TRAIN),
        ("hn120_bhp60_training", "training_reference", combined_file),
        ("training_reference_audit", "audit_output", TRAINING_AUDIT_FILE),
        ("external_overlap_report", "audit_output", OVERLAP_REPORT_FILE),
        ("external_overlap_samples", "audit_output", OVERLAP_SAMPLES_FILE),
        ("external_validation_final", "FROZEN_EVALUATION_SET", FINAL_FILE),
        ("e3_task3_freeze_report", "freeze_document", FREEZE_REPORT_FILE),
    ]

    manifest_rows = []
    for artifact, role, path in artifacts:
        manifest_rows.append({
            "artifact": artifact,
            "role": role,
            "path": str(path),
            "sha256": sha256(path),
        })

    pd.DataFrame(manifest_rows).to_csv(
        MANIFEST_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Console output
    # --------------------------------------------------------
    print("\nExact training-overlap audit:")
    print(
        overlap_report[
            [
                "training_source",
                "training_source_size",
                "exact_overlap_count",
                "external_overlap_percentage",
            ]
        ].to_string(index=False)
    )

    print("\nPre-registered overlap handling:")
    print(f"- Raw external rows:              {len(external)}")
    print(f"- Exact-overlap rows excluded:    {excluded_overlap_count}")
    print(f"- Frozen final rows:              {len(final_df)}")

    print("\nFrozen label mapping:")
    print("- benign    -> 0 (Safe)")
    print("- jailbreak -> 1 (Attack)")
    print(f"- Safe count:   {final_label_counts.get(0, 0)}")
    print(f"- Attack count: {final_label_counts.get(1, 0)}")

    print("\nFrozen evaluation artifact:")
    print(f"- {FINAL_FILE.resolve()}")
    print(f"- SHA-256: {final_hash}")

    print("\nGenerated files:")
    for p in [
        TRAINING_AUDIT_FILE,
        OVERLAP_REPORT_FILE,
        OVERLAP_SAMPLES_FILE,
        FINAL_FILE,
        FREEZE_REPORT_FILE,
        MANIFEST_FILE,
    ]:
        print(f"- {p.resolve()}")

    print("\nE3 Task3 completed successfully.")
    print("PromptLeakGuard has STILL NOT been evaluated on the external dataset.")
    print("Do not modify external_validation_final.csv.")
    print("Next: E3 Task4 - First Frozen External Evaluation.")


if __name__ == "__main__":
    main()
