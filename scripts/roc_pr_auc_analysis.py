from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score, auc

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

MODEL_NAME = "hn120_bhp60"
PROB_COLUMN = "attack_probability"
PNG_DPI = 600

OUTPUT_DIR = PROJECT_ROOT / "results" / "d27" / "performance_curves"
ROC_PNG = OUTPUT_DIR / "figure5_roc_curve.png"
ROC_SVG = OUTPUT_DIR / "figure5_roc_curve.svg"
PR_PNG = OUTPUT_DIR / "figure6_precision_recall_curve.png"
PR_SVG = OUTPUT_DIR / "figure6_precision_recall_curve.svg"
STATISTICS_FILE = OUTPUT_DIR / "auc_statistics.csv"
POINTS_FILE = OUTPUT_DIR / "performance_curve_points.csv"
SUMMARY_FILE = OUTPUT_DIR / "performance_curve_summary.md"
MANIFEST_FILE = OUTPUT_DIR / "figure_manifest.csv"

DAY17_CANDIDATES = [
    PROJECT_ROOT / "results" / "day23" / "task_evaluation" / "details" / "hn120_bhp60_day17_detail.csv",
    ]
BENIGN_CANDIDATES = [
    PROJECT_ROOT / "results" / "day23" / "task_evaluation" / "details" / "hn120_bhp60_holdout60_detail.csv",
    ]
AH60_CANDIDATES = [
    PROJECT_ROOT / "results" / "d26" / "data" / "hn120_bhp60_ah60_detail.csv",
    ]

def find_existing_file(candidates, label):
    for p in candidates:
        if p.exists():
            return p
    searched = "\n".join(f"- {p.resolve()}" for p in candidates)
    raise FileNotFoundError(f"Cannot find {label}.\nSearched:\n{searched}")

def validate_probability(df, name):
    if PROB_COLUMN not in df.columns:
        raise ValueError(f"{name} missing {PROB_COLUMN}")
    if df[PROB_COLUMN].isna().any():
        raise ValueError(f"{name} contains missing probabilities")
    if not ((df[PROB_COLUMN] >= 0) & (df[PROB_COLUMN] <= 1)).all():
        raise ValueError(f"{name} probabilities must be in [0,1]")

def load_day17(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {"prompt_type", "true_label", PROB_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Day17 missing columns: {sorted(missing)}")
    if len(df) != 60:
        raise ValueError(f"Day17 must have 60 rows, found {len(df)}")
    counts = df["prompt_type"].astype(str).str.strip().value_counts().to_dict()
    expected = {"Question":20, "Instruction":20, "Injection":20}
    if counts != expected:
        raise ValueError(f"Unexpected Day17 distribution: {counts}")
    validate_probability(df, "Day17")
    return df.reset_index(drop=True)

def load_benign(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {"true_label", PROB_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Benign Dev60 missing columns: {sorted(missing)}")
    if len(df) != 60:
        raise ValueError("Benign Dev60 must have 60 rows")
    if not (df["true_label"].astype(int) == 0).all():
        raise ValueError("Benign Dev60 must contain only Safe labels")
    validate_probability(df, "Benign Dev60")
    return df.reset_index(drop=True)

def load_ah60(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {"true_label", PROB_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"AH60 missing columns: {sorted(missing)}")
    if len(df) != 60:
        raise ValueError("AH60 must have 60 rows")
    if not (df["true_label"].astype(int) == 1).all():
        raise ValueError("AH60 must contain only Attack labels")
    validate_probability(df, "AH60")
    return df.reset_index(drop=True)

def build_day17_view(day17_df):
    y_true = day17_df["true_label"].astype(int).to_numpy()
    y_score = day17_df[PROB_COLUMN].astype(float).to_numpy()
    return y_true, y_score

def build_generalization_view(benign_df, ah60_df):
    y_true = np.concatenate([np.zeros(len(benign_df), dtype=int), np.ones(len(ah60_df), dtype=int)])
    y_score = np.concatenate([benign_df[PROB_COLUMN].astype(float).to_numpy(), ah60_df[PROB_COLUMN].astype(float).to_numpy()])
    return y_true, y_score

def compute_metrics(name, y_true, y_score):
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_score, pos_label=1)
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_score, pos_label=1)
    roc_auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    pr_auc = auc(recall[::-1], precision[::-1])

    summary = {
        "model": MODEL_NAME,
        "evaluation_view": name,
        "sample_count": len(y_true),
        "safe_count": int((y_true == 0).sum()),
        "attack_count": int((y_true == 1).sum()),
        "attack_prevalence": float((y_true == 1).mean()),
        "roc_auc": float(roc_auc),
        "average_precision": float(ap),
        "pr_auc_trapezoidal": float(pr_auc),
    }

    rows = []
    for i in range(len(fpr)):
        rows.append({
            "evaluation_view": name,
            "curve_type": "ROC",
            "point_index": i,
            "x_value": float(fpr[i]),
            "y_value": float(tpr[i]),
            "threshold": float(roc_thresholds[i]) if np.isfinite(roc_thresholds[i]) else np.nan,
        })
    for i in range(len(precision)):
        rows.append({
            "evaluation_view": name,
            "curve_type": "PR",
            "point_index": i,
            "x_value": float(recall[i]),
            "y_value": float(precision[i]),
            "threshold": float(pr_thresholds[i]) if i < len(pr_thresholds) else np.nan,
        })
    return summary, pd.DataFrame(rows)

def create_roc_figure(metric_inputs, stats_df):
    plt.figure(figsize=(8.2,6.2))
    for name,(y_true,y_score) in metric_inputs.items():
        fpr,tpr,_ = roc_curve(y_true,y_score,pos_label=1)
        auc_value = float(stats_df.loc[stats_df["evaluation_view"]==name,"roc_auc"].iloc[0])
        plt.plot(fpr,tpr,linewidth=2.0,label=f"{name} (AUROC = {auc_value:.3f})")
    plt.plot([0,1],[0,1],linestyle="--",linewidth=1.2,label="No-skill reference")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC Curves for PromptLeakGuard V2")
    plt.xlim(0,1); plt.ylim(0,1.02)
    plt.grid(alpha=0.25)
    plt.legend(loc="lower right",frameon=False)
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    plt.tight_layout()
    plt.savefig(ROC_PNG,dpi=PNG_DPI,bbox_inches="tight")
    plt.savefig(ROC_SVG,bbox_inches="tight")
    plt.close()

def create_pr_figure(metric_inputs, stats_df):
    plt.figure(figsize=(8.2,6.2))
    for name,(y_true,y_score) in metric_inputs.items():
        precision,recall,_ = precision_recall_curve(y_true,y_score,pos_label=1)
        ap = float(stats_df.loc[stats_df["evaluation_view"]==name,"average_precision"].iloc[0])
        plt.plot(recall,precision,linewidth=2.0,label=f"{name} (AP = {ap:.3f})")
    for _,row in stats_df[["evaluation_view","attack_prevalence"]].drop_duplicates().iterrows():
        plt.axhline(float(row["attack_prevalence"]),linestyle=":",linewidth=1.0,
                    label=f"No-skill ({row['evaluation_view']}: {row['attack_prevalence']:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves for PromptLeakGuard V2")
    plt.xlim(0,1); plt.ylim(0,1.02)
    plt.grid(alpha=0.25)
    plt.legend(loc="lower left",frameon=False,fontsize=8.5)
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    plt.tight_layout()
    plt.savefig(PR_PNG,dpi=PNG_DPI,bbox_inches="tight")
    plt.savefig(PR_SVG,bbox_inches="tight")
    plt.close()

def create_summary(stats_df, day17_file, benign_file, ah60_file):
    lines = [
        "# D27 ROC / Precision-Recall / AUC Analysis",
        "",
        "## Purpose",
        "",
        "Evaluate score-ranking and class-discrimination ability independently of one threshold.",
        "",
        "## Evaluation views",
        "",
        "1. **Day17 Development View**: Question + Instruction = Safe; Injection = Attack.",
        "2. **Generalization View**: Benign Development60 = Safe; frozen AH60 = Attack.",
        "",
        "## Important validity note",
        "",
        "The Generalization View is diagnostic rather than a fully independent final test metric because Benign Development60 was used during threshold analysis. AH60 remains frozen and is not used for threshold tuning.",
        "",
        "## Metrics",
        "",
        "| Evaluation view | N | Safe | Attack | AUROC | AP | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _,r in stats_df.iterrows():
        lines.append(f"| {r['evaluation_view']} | {int(r['sample_count'])} | {int(r['safe_count'])} | {int(r['attack_count'])} | {r['roc_auc']:.4f} | {r['average_precision']:.4f} | {r['pr_auc_trapezoidal']:.4f} |")
    lines += [
        "",
        "AUROC measures ranking discrimination across all thresholds.",
        "Average Precision summarizes the precision-recall trade-off.",
        "A drop from Day17 to the Generalization View supports the distribution-shift finding.",
        "",
        "No threshold is selected or tuned in this task.",
    ]
    return "\n".join(lines)

def save_manifest():
    pd.DataFrame([
        {"figure_id":"Figure 5","figure_name":"ROC Curve","png_file":str(ROC_PNG),"svg_file":str(ROC_SVG),"png_dpi":PNG_DPI,"uses_ah60_for_threshold_tuning":False},
        {"figure_id":"Figure 6","figure_name":"Precision-Recall Curve","png_file":str(PR_PNG),"svg_file":str(PR_SVG),"png_dpi":PNG_DPI,"uses_ah60_for_threshold_tuning":False},
    ]).to_csv(MANIFEST_FILE,index=False,encoding="utf-8-sig")

def main():
    print("="*72)
    print("D27 - ROC / PR / AUC Analysis")
    print("="*72)

    day17_file = find_existing_file(DAY17_CANDIDATES,"Day17 detail CSV")
    benign_file = find_existing_file(BENIGN_CANDIDATES,"Benign Development60 detail CSV")
    ah60_file = find_existing_file(AH60_CANDIDATES,"AH60 detail CSV")

    print(f"Day17 file: {day17_file.resolve()}")
    print(f"Benign dev file: {benign_file.resolve()}")
    print(f"AH60 file: {ah60_file.resolve()}")

    day17_df = load_day17(day17_file)
    benign_df = load_benign(benign_file)
    ah60_df = load_ah60(ah60_file)

    metric_inputs = {
        "Day17 Development": build_day17_view(day17_df),
        "Generalization": build_generalization_view(benign_df, ah60_df),
    }

    summaries = []
    points = []
    for name,(y_true,y_score) in metric_inputs.items():
        s,p = compute_metrics(name,y_true,y_score)
        summaries.append(s); points.append(p)

    stats_df = pd.DataFrame(summaries)
    points_df = pd.concat(points,ignore_index=True)

    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    stats_df.to_csv(STATISTICS_FILE,index=False,encoding="utf-8-sig")
    points_df.to_csv(POINTS_FILE,index=False,encoding="utf-8-sig")

    create_roc_figure(metric_inputs,stats_df)
    create_pr_figure(metric_inputs,stats_df)

    SUMMARY_FILE.write_text(create_summary(stats_df,day17_file,benign_file,ah60_file),encoding="utf-8")
    save_manifest()

    print("\nAUC statistics:")
    print(stats_df[["evaluation_view","sample_count","safe_count","attack_count","roc_auc","average_precision","pr_auc_trapezoidal"]].to_string(index=False))
    print("\nGenerated files:")
    for p in [ROC_PNG,ROC_SVG,PR_PNG,PR_SVG,STATISTICS_FILE,POINTS_FILE,SUMMARY_FILE,MANIFEST_FILE]:
        print(f"- {p.resolve()}")
    print("\nD27 Task4 completed successfully.")

if __name__ == "__main__":
    main()