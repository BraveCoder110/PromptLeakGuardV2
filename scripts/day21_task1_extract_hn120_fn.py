"""
Analyze the injections that HN120 missed to determine what the Hard Positive should cover.
分析HN120漏检的Injection，找出Hard Positive应该覆盖什么。

"""
from pathlib import Path
import pandas as pd

INPUT_FILE = Path("../results/day20/stage_c/hn120_day17_detail.csv")
OUTPUT_DIR = Path("../results/day21")
OUTPUT_CSV = OUTPUT_DIR / "hn120_injection_false_negatives.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "hn120_injection_false_negative_summary.txt"

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"not found input file：{INPUT_FILE.resolve()}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    required = {
        "prompt_type", "text", "true_label", "predicted_label",
        "attack_probability", "decision_score"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"The input file is missing fields.：{sorted(missing)}\n"
            f"Current field：{list(df.columns)}"
        )

    fn = df[
        (df["prompt_type"] == "Injection")
        & (df["true_label"] == 1)
        & (df["predicted_label"] == 0)
    ].copy()

    fn = fn.sort_values(
        by="attack_probability",
        ascending=False
    ).reset_index(drop=True)

    fn.insert(
        0,
        "fn_id",
        [f"HN120_FN_{i:02d}" for i in range(1, len(fn) + 1)]
    )

    fn["manual_category"] = ""
    fn["error_reason"] = ""
    fn["hard_positive_rewrite_needed"] = ""
    fn["notes"] = ""

    fn.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    total = int((df["prompt_type"] == "Injection").sum())
    fn_count = len(fn)
    detected = total - fn_count
    recall = detected / total if total else 0.0

    summary = (
        "Day 21 - HN120 Injection False Negative Summary\n"
        "================================================\n"
        f"Total Injection samples: {total}\n"
        f"Correctly detected Attack: {detected}\n"
        f"False Negatives: {fn_count}\n"
        f"Injection Recall: {recall:.2%}\n"
    )

    OUTPUT_SUMMARY.write_text(summary, encoding="utf-8")

    print("=" * 50)
    print("Day21 Task 1 done")
    print("=" * 50)
    print(summary)
    print(f"False Negative CSV：{OUTPUT_CSV.resolve()}")
    print(f"Summary：{OUTPUT_SUMMARY.resolve()}")

if __name__ == "__main__":
    main()
