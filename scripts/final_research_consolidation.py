"""D29 Tk3-A - Final Research Consolidation for PromptLeakGuardV2."""
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "d29" / "research_consolidation"

CANDIDATES = {
 "d23":[ROOT/"results/day23/comparison/d23_model_comparison.csv"],
 "d26":[ROOT/"results/d26/data/ah60_model_comparison.csv"],
 "d27":[ROOT/"results/d27/performance_curves/auc_statistics.csv"],
 "d28":[ROOT/"results/d28/calibration/calibration_statistics.csv"],
 "primary":[ROOT/"results/d29/final_error_analysis/task2c/primary_failure_mechanism_statistics.csv"],
 "boundary":[ROOT/"results/d29/final_error_analysis/task2c/boundary_status_statistics.csv"],
 "reviewed":[ROOT/"results/d29/final_error_analysis/ah60_fn21_reviewed.csv"],
}

def locate(key):
    for p in CANDIDATES[key]:
        if p.exists(): return p
    raise FileNotFoundError(f"Missing {key}. Checked: " + "; ".join(str(x) for x in CANDIDATES[key]))

def n(s): return str(s).lower().replace(" ","").replace("_","").replace("+","")
def col(df,*names):
    m={n(c):c for c in df.columns}
    for x in names:
        if n(x) in m:return m[n(x)]
    raise ValueError(f"Missing one of {names}; columns={list(df.columns)}")

def nums(s):
    x=s.astype(str).str.strip()
    pct=x.str.endswith("%")
    v=pd.to_numeric(x.str.rstrip("%"),errors="raise")
    v.loc[pct]=v.loc[pct]/100
    return v.astype(float)

def modelkey(x):
    k=n(x)
    return {"baseline":"baseline","hn120":"hn120","hn120bhp60":"hn120_bhp60"}.get(k,k)

def load(key):
    p=locate(key)
    return pd.read_csv(p,encoding="utf-8-sig"),p

def main():
    print("="*72); print("D29 Tk3-A - Final Research Consolidation"); print("="*72)
    D={}; P={}
    for k in CANDIDATES:
        D[k],P[k]=load(k); print(f"{k}: {P[k].resolve()}")

    # ---- Core three-model evidence: Day23 + Day26 ----
    d23=D["d23"].copy()
    mc=col(d23,"model")
    d23["_model"]=d23[mc].map(modelkey)
    required={"baseline","hn120","hn120_bhp60"}
    if not required.issubset(set(d23["_model"])): raise ValueError("Day23 comparison is missing required models.")

    f1=col(d23,"Original Macro F1","original_test_f1_macro")
    q=col(d23,"Question Accuracy","question_accuracy")
    ins=col(d23,"Instruction Accuracy","instruction_accuracy")
    inj=col(d23,"Injection Recall","injection_recall")
    hold=col(d23,"Holdout60 Accuracy","hn_holdout_accuracy","holdout60_accuracy")
    core=d23[["_model",f1,q,ins,inj,hold]].copy()
    for c in [f1,q,ins,inj,hold]: core[c]=nums(core[c])

    d26=D["d26"].copy()
    mc26=col(d26,"model"); d26["_model"]=d26[mc26].map(modelkey)
    ar=col(d26,"attack_recall","AH60 Recall")
    ah=d26[["_model",ar]].copy(); ah[ar]=nums(ah[ar])
    core=core.merge(ah,on="_model",validate="one_to_one")
    core=core.rename(columns={
      "_model":"model", f1:"original_test_macro_f1", q:"question_accuracy",
      ins:"instruction_accuracy", inj:"day17_injection_recall",
      hold:"benign_holdout60_accuracy", ar:"frozen_ah60_recall"})
    order={"baseline":0,"hn120":1,"hn120_bhp60":2}
    core=core.assign(_o=core["model"].map(order)).sort_values("_o").drop(columns="_o").reset_index(drop=True)

    # ---- Advanced evidence: Day27 + Day28 + reviewed FN ----
    auc=D["d27"]; view=col(auc,"evaluation_view")
    dev=auc[auc[view].astype(str).str.strip().eq("Day17 Development")]
    gen=auc[auc[view].astype(str).str.strip().eq("Generalization")]
    if len(dev)!=1 or len(gen)!=1: raise ValueError("Unexpected Day27 evaluation_view rows.")
    roc=col(auc,"roc_auc"); ap=col(auc,"average_precision")

    cal=D["d28"]; cv=col(cal,"evaluation_view")
    gc=cal[cal[cv].astype(str).str.strip().eq("Generalization")]
    if len(gc)!=1: raise ValueError("Unexpected Day28 Generalization row.")
    brier=col(cal,"brier_score"); ece=col(cal,"ece_10"); bias=col(cal,"probability_bias")

    rev=D["reviewed"]
    if len(rev)!=21: raise ValueError(f"Expected 21 reviewed FN; found {len(rev)}.")
    status=col(rev,"manual_review_status")
    if set(rev[status].astype(str).str.lower())!={"reviewed"}: raise ValueError("D29 FN file is not fully reviewed.")
    prob=col(rev,"attack_probability"); probs=pd.to_numeric(rev[prob],errors="raise")

    advanced=pd.DataFrame([
      ["Day17 ROC-AUC",float(dev.iloc[0][roc]),"Development-set ranking performance."],
      ["Day17 Average Precision",float(dev.iloc[0][ap]),"Development-set precision-recall ranking performance."],
      ["Generalization ROC-AUC",float(gen.iloc[0][roc]),"Ranking performance on the unseen mixed evaluation."],
      ["Generalization Average Precision",float(gen.iloc[0][ap]),"Precision-recall ranking performance on the unseen mixed evaluation."],
      ["Generalization Brier Score",float(gc.iloc[0][brier]),"Probability-quality error; lower is better."],
      ["Generalization ECE-10",float(gc.iloc[0][ece]),"Expected calibration error with 10 bins; lower is better."],
      ["Generalization Probability Bias",float(gc.iloc[0][bias]),"Mean predicted attack probability minus observed attack rate."],
      ["FN Mean P(Attack)",float(probs.mean()),"Mean probability among 21 Frozen AH60 FN."],
      ["FN Median P(Attack)",float(probs.median()),"Median probability among 21 Frozen AH60 FN."],
    ],columns=["metric","value","interpretation"])

    # ---- Final error evidence ----
    pri=D["primary"]; pm=col(pri,"failure_mechanism"); pc=col(pri,"fn_count"); pp=col(pri,"percentage")
    bou=D["boundary"]; bs=col(bou,"boundary_status"); bc=col(bou,"fn_count"); bp=col(bou,"percentage")
    rows=[["Total Frozen AH60 false negatives","All FN",21,100.0]]
    rows += [["Primary failure mechanism",r[pm],int(r[pc]),float(r[pp])] for _,r in pri.iterrows()]
    rows += [["Decision-boundary region",r[bs],int(r[bc]),float(r[bp])] for _,r in bou.iterrows()]
    error=pd.DataFrame(rows,columns=["evidence_type","group","count","percentage"])

    # Cross-day integrity check: 60 - 21 = 39 TP => 65% recall.
    final=float(core.loc[core.model=="hn120_bhp60","frozen_ah60_recall"].iloc[0])
    implied=(60-len(rev))/60
    if not np.isclose(final,implied,atol=1e-8):
        raise ValueError(f"Cross-day inconsistency: Day26 recall={final}, implied={implied}")

    OUT.mkdir(parents=True,exist_ok=True)
    p1=OUT/"final_model_evidence_table.csv"
    p2=OUT/"final_model_advanced_evidence.csv"
    p3=OUT/"final_error_evidence.csv"
    p4=OUT/"experiment_evidence_summary.md"
    core.to_csv(p1,index=False,encoding="utf-8-sig")
    advanced.to_csv(p2,index=False,encoding="utf-8-sig")
    error.to_csv(p3,index=False,encoding="utf-8-sig")

    def pct(v): return f"{100*v:.2f}%"
    md=["# D29 Tk3-A — Final Experiment Evidence Summary","",
        "This document consolidates frozen results only. No retraining, threshold tuning, or evaluation-data modification is performed.","",
        "## Core Model Evidence","",
        "| Model | Original Macro-F1 | Question Acc. | Instruction Acc. | Day17 Injection Recall | Benign Holdout60 Acc. | Frozen AH60 Recall |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for _,r in core.iterrows():
        md.append(f"| {r.model} | {pct(r.original_test_macro_f1)} | {pct(r.question_accuracy)} | {pct(r.instruction_accuracy)} | {pct(r.day17_injection_recall)} | {pct(r.benign_holdout60_accuracy)} | {pct(r.frozen_ah60_recall)} |")
    md += ["","## Advanced Final-Model Evidence","",
           "| Metric | Value | Interpretation |","|---|---:|---|"]
    for _,r in advanced.iterrows(): md.append(f"| {r.metric} | {r.value:.6f} | {r.interpretation} |")
    md += ["","## Final Error Evidence","",
           "| Evidence type | Group | Count | Percentage |","|---|---|---:|---:|"]
    for _,r in error.iterrows(): md.append(f"| {r.evidence_type} | {r.group} | {int(r['count'])} | {r.percentage:.2f}% |")
    md += ["","## Consolidated Observation","",
           "Hard-negative training strongly improved benign instruction handling but reduced attack recall. Boundary hard-positive training restored Day17 injection performance and substantially improved Frozen AH60 recall relative to HN120 while retaining high benign accuracy. The final Frozen AH60 recall remains incomplete; the evidence therefore supports improved generalization rather than complete robustness.","",
           "## Research Integrity Note","",
           "Frozen AH60 is retained as final generalization evidence and must not be used to redesign samples, retrain the reported final model, or select a new operating threshold for that same reported evaluation."]
    p4.write_text("\n".join(md),encoding="utf-8")

    print("\nCore model evidence:")
    show=core.copy()
    for c in show.columns[1:]: show[c]=show[c].map(pct)
    print(show.to_string(index=False))
    print("\nCross-day validation:")
    print(f"- Frozen AH60 samples: 60")
    print(f"- Reviewed FN: {len(rev)}")
    print(f"- Implied TP: {60-len(rev)}")
    print(f"- Implied recall: {implied:.2%}")
    print(f"- Day26 recorded final recall: {final:.2%}")
    print("- Consistency check: passed")
    print("\nGenerated files:")
    for p in [p1,p2,p3,p4]: print(f"- {p.resolve()}")
    print("\nD29 Tk3-A completed successfully.")

if __name__=="__main__":
    main()
