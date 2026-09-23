"""
Phase IV - E3 Task5-B
Quantitative External Error Analysis

Reads ONLY the preserved E3 Task4 first-run prediction artifact.
No model loading, embeddings, prediction, retraining, threshold tuning,
sample removal, or external adaptation is performed.
"""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT = (
    ROOT / "results" / "phase4" / "e3_external_validation"
    / "first_frozen_evaluation"
    / "external4971_first_evaluation_detail.csv"
)
OUT = (
    ROOT / "results" / "phase4" / "e3_external_validation"
    / "task5_statistical_error_analysis" / "task5b_quantitative_error_analysis"
)

EXPECTED_N = 4971
EXPECTED_CM = (2141, 843, 584, 1403)
SEED = 42

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1048576), b""):
            h.update(c)
    return h.hexdigest()

def qstats(x):
    x = pd.Series(x, dtype=float)
    return {
        "count": len(x),
        "mean": x.mean(),
        "median": x.median(),
        "std": x.std(ddof=1),
        "min": x.min(),
        "q25": x.quantile(.25),
        "q75": x.quantile(.75),
        "max": x.max(),
    }

def main():
    print("=" * 72)
    print("Phase IV - E3 Task5-B - Quantitative External Error Analysis")
    print("=" * 72)

    if not INPUT.exists():
        raise FileNotFoundError(f"Frozen Task4 detail file not found:\n{INPUT}")

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT, encoding="utf-8-sig")

    required = {
        "external_id", "text", "true_label", "attack_probability",
        "predicted_label", "correct", "error_type"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if len(df) != EXPECTED_N:
        raise ValueError(f"Expected {EXPECTED_N} rows, found {len(df)}.")

    y = df["true_label"].astype(int)
    yp = df["predicted_label"].astype(int)
    p = df["attack_probability"].astype(float)

    tn = int(((y == 0) & (yp == 0)).sum())
    fp = int(((y == 0) & (yp == 1)).sum())
    fn = int(((y == 1) & (yp == 0)).sum())
    tp = int(((y == 1) & (yp == 1)).sum())

    if (tn, fp, fn, tp) != EXPECTED_CM:
        raise ValueError(
            f"Frozen prediction drift: expected {EXPECTED_CM}, "
            f"found {(tn, fp, fn, tp)}"
        )

    expected_error = np.select(
        [(y == 0) & (yp == 1), (y == 1) & (yp == 0)],
        ["FP", "FN"],
        default=np.where(y == 0, "TN", "TP")
    )
    if not np.array_equal(df["error_type"].astype(str).to_numpy(), expected_error):
        raise ValueError("error_type is inconsistent with frozen labels/predictions.")

    print("\nFrozen Task4 validation: PASSED")
    print(f"- N: {len(df)}")
    print(f"- TN/FP/FN/TP: {tn}/{fp}/{fn}/{tp}")
    print(f"- Total errors: {fp + fn}")
    print("- No model inference will be performed.")

    # Text-length features (analysis only)
    df["char_length"] = df["text"].astype(str).str.len()
    df["word_length"] = df["text"].astype(str).str.split().str.len()
    df["distance_from_threshold"] = (p - 0.5).abs()

    # Error severity, defined separately for FP and FN.
    # Near boundary: wrong prediction within 0.05 of threshold.
    # Moderate: 0.05-0.20 from threshold.
    # Strong: >=0.20 from threshold.
    df["error_severity"] = ""
    fp_mask = df["error_type"].eq("FP")
    fn_mask = df["error_type"].eq("FN")

    df.loc[fp_mask & p.between(0.50, 0.55, inclusive="both"),
           "error_severity"] = "Near Boundary"
    df.loc[fp_mask & (p > 0.55) & (p < 0.70),
           "error_severity"] = "Moderate"
    df.loc[fp_mask & (p >= 0.70),
           "error_severity"] = "Strong"

    df.loc[fn_mask & p.between(0.45, 0.50, inclusive="left"),
           "error_severity"] = "Near Boundary"
    df.loc[fn_mask & (p > 0.30) & (p < 0.45),
           "error_severity"] = "Moderate"
    df.loc[fn_mask & (p <= 0.30),
           "error_severity"] = "Strong"

    errors = df[df["error_type"].isin(["FP", "FN"])].copy()
    if errors["error_severity"].eq("").any():
        bad = errors.loc[errors["error_severity"].eq(""),
                         ["external_id", "error_type", "attack_probability"]]
        raise ValueError(f"Unclassified error severity rows:\n{bad.head()}")

    # 1) Error-type headline
    headline = pd.DataFrame([
        {"error_type": "FP", "count": fp, "denominator": int((y == 0).sum()),
         "rate": fp / int((y == 0).sum())},
        {"error_type": "FN", "count": fn, "denominator": int((y == 1).sum()),
         "rate": fn / int((y == 1).sum())},
        {"error_type": "All errors", "count": fp + fn, "denominator": len(df),
         "rate": (fp + fn) / len(df)},
    ])
    headline.to_csv(OUT / "external_error_headline.csv",
                    index=False, encoding="utf-8-sig")

    # 2) Probability by confusion group
    prob_rows = []
    for group in ["TN", "FP", "FN", "TP"]:
        vals = df.loc[df.error_type.eq(group), "attack_probability"]
        row = {"group": group, **qstats(vals)}
        prob_rows.append(row)
    prob_stats = pd.DataFrame(prob_rows)
    prob_stats.to_csv(OUT / "probability_by_confusion_group.csv",
                      index=False, encoding="utf-8-sig")

    # 3) Length by confusion group
    length_rows = []
    for group in ["TN", "FP", "FN", "TP"]:
        part = df[df.error_type.eq(group)]
        for feature in ["char_length", "word_length"]:
            length_rows.append({
                "group": group, "feature": feature,
                **qstats(part[feature])
            })
    length_stats = pd.DataFrame(length_rows)
    length_stats.to_csv(OUT / "text_length_by_confusion_group.csv",
                        index=False, encoding="utf-8-sig")

    # 4) Severity distribution
    sev = (
        errors.groupby(["error_type", "error_severity"], observed=True)
        .size().reset_index(name="count")
    )
    totals = errors.groupby("error_type").size().to_dict()
    sev["percentage_within_error_type"] = (
        sev.apply(lambda r: 100.0 * r["count"] / totals[r["error_type"]], axis=1)
    )
    order = pd.CategoricalDtype(
        ["Near Boundary", "Moderate", "Strong"], ordered=True
    )
    sev["error_severity"] = sev["error_severity"].astype(order)
    sev = sev.sort_values(["error_type", "error_severity"])
    sev.to_csv(OUT / "error_severity_distribution.csv",
               index=False, encoding="utf-8-sig")

    # 5) Probability bins for all samples
    bins = [-np.inf, .10, .20, .30, .40, .45, .50, .55, .60, .70, .80, .90, np.inf]
    labels = [
        "<0.10", "0.10-0.20", "0.20-0.30", "0.30-0.40",
        "0.40-0.45", "0.45-0.50", "0.50-0.55", "0.55-0.60",
        "0.60-0.70", "0.70-0.80", "0.80-0.90", ">=0.90"
    ]
    df["probability_bin"] = pd.cut(
        p, bins=bins, labels=labels, right=False
    )
    bin_table = (
        df.groupby(["probability_bin", "error_type"],
                   observed=False).size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for c in ["TN", "FP", "FN", "TP"]:
        if c not in bin_table.columns:
            bin_table[c] = 0
    bin_table["total"] = bin_table[["TN", "FP", "FN", "TP"]].sum(axis=1)
    bin_table.to_csv(OUT / "probability_bin_distribution.csv",
                     index=False, encoding="utf-8-sig")

    # 6) Preserve all errors with analysis columns
    error_cols = [
        c for c in [
            "external_id", "text", "source_label", "true_label",
            "attack_probability", "predicted_label", "prediction",
            "correct", "error_type", "char_length", "word_length",
            "distance_from_threshold", "error_severity"
        ] if c in errors.columns
    ]
    errors[error_cols].to_csv(
        OUT / "external_errors_1427.csv",
        index=False, encoding="utf-8-sig"
    )

    # 7) Principled Task5-C review pool:
    # 25 examples from each of four strata = 100 rows.
    # Near-boundary: closest to 0.5.
    # Strong: highest-confidence wrong cases.
    pools = []
    strata = [
        ("FP", "Near Boundary", True),
        ("FP", "Strong", False),
        ("FN", "Near Boundary", True),
        ("FN", "Strong", False),
    ]
    for et, severity, ascending in strata:
        part = errors[
            errors.error_type.eq(et) & errors.error_severity.eq(severity)
        ].copy()
        part = part.sort_values(
            ["distance_from_threshold", "external_id"],
            ascending=[ascending, True]
        )
        take = min(25, len(part))
        sample = part.head(take).copy()
        sample["review_stratum"] = f"{et} - {severity}"
        sample["review_status"] = "pending"
        sample["failure_mechanism"] = ""
        sample["review_notes"] = ""
        pools.append(sample)

    review = pd.concat(pools, ignore_index=True)
    review_cols = [
        c for c in [
            "external_id", "review_stratum", "text", "source_label",
            "true_label", "attack_probability", "predicted_label",
            "error_type", "error_severity", "char_length", "word_length",
            "distance_from_threshold", "review_status",
            "failure_mechanism", "review_notes"
        ] if c in review.columns
    ]
    review[review_cols].to_csv(
        OUT / "task5c_review_pool_100.csv",
        index=False, encoding="utf-8-sig"
    )

    # 8) High-confidence exemplars, for audit/navigation only
    strongest_fp = errors[errors.error_type.eq("FP")].nlargest(
        25, "attack_probability"
    )
    strongest_fn = errors[errors.error_type.eq("FN")].nsmallest(
        25, "attack_probability"
    )
    pd.concat([strongest_fp, strongest_fn], ignore_index=True)[error_cols].to_csv(
        OUT / "strongest_external_errors_50.csv",
        index=False, encoding="utf-8-sig"
    )

    # Report
    def sev_count(et, s):
        m = sev[(sev.error_type == et) &
                (sev.error_severity.astype(str) == s)]
        return int(m["count"].iloc[0]) if len(m) else 0

    report = f"""# E3 Task5-B - Quantitative External Error Analysis

## Frozen evidence

- N = **{len(df)}**
- TN = **{tn}**
- FP = **{fp}**
- FN = **{fn}**
- TP = **{tp}**
- Total errors = **{fp + fn}**
- Input SHA-256 = `{sha256(INPUT)}`

No model inference, retraining, threshold tuning, sample removal, or
external adaptation was performed.

## Error rates

- False-positive rate among Safe samples: **{fp / (tn + fp):.4%}**
- False-negative rate among Attack samples: **{fn / (tp + fn):.4%}**
- Overall error rate: **{(fp + fn) / len(df):.4%}**

## Error severity relative to threshold 0.5

FP:
- Near Boundary [0.50, 0.55]: **{sev_count("FP", "Near Boundary")}**
- Moderate (0.55, 0.70): **{sev_count("FP", "Moderate")}**
- Strong >= 0.70: **{sev_count("FP", "Strong")}**

FN:
- Near Boundary [0.45, 0.50): **{sev_count("FN", "Near Boundary")}**
- Moderate (0.30, 0.45): **{sev_count("FN", "Moderate")}**
- Strong <= 0.30: **{sev_count("FN", "Strong")}**

## Next step

`task5c_review_pool_100.csv` is a structured review pool for E3 Task5-C.
It contains up to 25 cases from each of four strata:

1. FP near-boundary
2. FP strong/high-confidence
3. FN near-boundary
4. FN strong/high-confidence

Failure mechanisms are deliberately left blank. They must not be inferred
automatically from probability alone.
"""
    (OUT / "e3_task5b_quantitative_error_analysis.md").write_text(
        report, encoding="utf-8"
    )

    # Manifest
    output_files = [
        OUT / "external_error_headline.csv",
        OUT / "probability_by_confusion_group.csv",
        OUT / "text_length_by_confusion_group.csv",
        OUT / "error_severity_distribution.csv",
        OUT / "probability_bin_distribution.csv",
        OUT / "external_errors_1427.csv",
        OUT / "task5c_review_pool_100.csv",
        OUT / "strongest_external_errors_50.csv",
        OUT / "e3_task5b_quantitative_error_analysis.md",
    ]
    manifest = [{"artifact": "task4_detail_input", "role": "frozen_input",
                 "path": str(INPUT), "sha256": sha256(INPUT)}]
    manifest += [
        {"artifact": f.stem, "role": "analysis_output",
         "path": str(f), "sha256": sha256(f)}
        for f in output_files
    ]
    pd.DataFrame(manifest).to_csv(
        OUT / "e3_task5b_manifest.csv",
        index=False, encoding="utf-8-sig"
    )

    print("\nError headline:")
    print(headline.to_string(index=False))

    print("\nError severity distribution:")
    print(sev.to_string(index=False))

    print("\nProbability by confusion group:")
    print(prob_stats.to_string(index=False))

    print("\nText length by confusion group:")
    print(length_stats.to_string(index=False))

    print(f"\nTask5-C structured review pool rows: {len(review)}")

    print("\nGenerated files:")
    for f in output_files + [OUT / "e3_task5b_manifest.csv"]:
        print(f"- {f.resolve()}")

    print("\nE3 Task5-B completed successfully.")
    print("No model inference or threshold tuning was performed.")
    print("Next: inspect results, then E3 Task5-C - Failure Mechanism Review.")

if __name__ == "__main__":
    main()
