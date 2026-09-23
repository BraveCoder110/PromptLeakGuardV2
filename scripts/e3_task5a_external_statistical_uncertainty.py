"""Phase IV - E3 Task5-A: External Statistical Uncertainty.
Reads preserved E3 Task4 predictions only. No model inference or tuning.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, precision_recall_curve, auc

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT/"results"/"phase4"/"e3_external_validation"/"first_frozen_evaluation"
OUT = ROOT/"results"/"phase4"/"e3_external_validation"/"task5_statistical_error_analysis"/"task5a_uncertainty"
DETAIL = IN_DIR/"external4971_first_evaluation_detail.csv"
SUMMARY = IN_DIR/"external4971_first_evaluation_summary.csv"
N, NS, NA = 4971, 2984, 1987
EXPECTED_CM = (2141,843,584,1403)
B, SEED = 10000, 42

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1048576),b""): h.update(c)
    return h.hexdigest()

def wilson(k,n,z=1.959963984540054):
    p=k/n; z2=z*z; d=1+z2/n
    c=(p+z2/(2*n))/d
    h=z*np.sqrt(p*(1-p)/n+z2/(4*n*n))/d
    return c-h,c+h

def prauc(y,s):
    p,r,_=precision_recall_curve(y,s)
    return auc(r,p)

def main():
    print("="*72)
    print("Phase IV - E3 Task5-A - External Statistical Uncertainty")
    print("="*72)
    if not DETAIL.exists() or not SUMMARY.exists():
        raise FileNotFoundError("E3 Task4 frozen detail/summary file not found.")
    OUT.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(DETAIL,encoding="utf-8-sig")
    sm=pd.read_csv(SUMMARY,encoding="utf-8-sig")
    req={"external_id","true_label","attack_probability","predicted_label","error_type"}
    if req-set(d.columns): raise ValueError(f"Missing columns: {sorted(req-set(d.columns))}")
    if len(d)!=N: raise ValueError(f"Expected {N} rows, found {len(d)}")
    y=d.true_label.astype(int).to_numpy()
    yp=d.predicted_label.astype(int).to_numpy()
    s=d.attack_probability.astype(float).to_numpy()
    si=np.where(y==0)[0]; ai=np.where(y==1)[0]
    if len(si)!=NS or len(ai)!=NA: raise ValueError("Frozen class counts changed.")
    tn=int(((y==0)&(yp==0)).sum()); fp=int(((y==0)&(yp==1)).sum())
    fn=int(((y==1)&(yp==0)).sum()); tp=int(((y==1)&(yp==1)).sum())
    if (tn,fp,fn,tp)!=EXPECTED_CM: raise ValueError("Task4 confusion matrix drift detected.")
    if len(sm)!=1 or abs(float(sm.iloc[0]["threshold"])-0.5)>1e-12:
        raise ValueError("Frozen threshold check failed.")
    print(f"\nFrozen first-run validation: PASSED")
    print(f"- N: {N}; Safe: {NS}; Attack: {NA}")
    print(f"- TN/FP/FN/TP: {tn}/{fp}/{fn}/{tp}")
    print("- No model inference will be performed.")

    specs=[("Accuracy",tn+tp,N),("Attack Precision",tp,tp+fp),
           ("Attack Recall",tp,tp+fn),("Safe Recall / Specificity",tn,tn+fp)]
    wr=[]
    for m,k,n in specs:
        lo,hi=wilson(k,n)
        wr.append([m,k,n,k/n,lo,hi,"Wilson score interval"])
    w=pd.DataFrame(wr,columns=["metric","success_count","trial_count","estimate","ci_lower","ci_upper","method"])
    w.to_csv(OUT/"external_wilson_confidence_intervals.csv",index=False,encoding="utf-8-sig")

    points={"Attack F1":f1_score(y,yp,pos_label=1),
            "Macro F1":f1_score(y,yp,average="macro"),
            "ROC-AUC":roc_auc_score(y,s),
            "Average Precision":average_precision_score(y,s),
            "PR-AUC (trapezoidal)":prauc(y,s)}
    rng=np.random.default_rng(SEED)
    dist={k:np.empty(B) for k in points}
    print(f"\nRunning {B:,} stratified bootstrap replicates...")
    for b in range(B):
        idx=np.concatenate([rng.choice(si,len(si),replace=True),rng.choice(ai,len(ai),replace=True)])
        yt,ytp,st=y[idx],yp[idx],s[idx]
        dist["Attack F1"][b]=f1_score(yt,ytp,pos_label=1)
        dist["Macro F1"][b]=f1_score(yt,ytp,average="macro")
        dist["ROC-AUC"][b]=roc_auc_score(yt,st)
        dist["Average Precision"][b]=average_precision_score(yt,st)
        dist["PR-AUC (trapezoidal)"][b]=prauc(yt,st)
        if (b+1)%1000==0: print(f"- Completed {b+1:,}/{B:,}")
    br=[]
    for m,v in dist.items():
        lo,hi=np.percentile(v,[2.5,97.5])
        br.append([m,points[m],lo,hi,v.mean(),v.std(ddof=1),B,SEED,"stratified percentile bootstrap"])
    boot=pd.DataFrame(br,columns=["metric","point_estimate","ci_lower","ci_upper","bootstrap_mean","bootstrap_std","bootstrap_replicates","random_seed","method"])
    boot.to_csv(OUT/"external_bootstrap_confidence_intervals.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame({"replicate":np.arange(1,B+1),**dist}).to_csv(OUT/"external_bootstrap_distribution.csv",index=False,encoding="utf-8-sig")

    comb=pd.concat([
        w[["metric","estimate","ci_lower","ci_upper","method"]],
        boot.rename(columns={"point_estimate":"estimate"})[["metric","estimate","ci_lower","ci_upper","method"]]
    ],ignore_index=True).rename(columns={"method":"uncertainty_method"})
    comb.to_csv(OUT/"external_statistical_uncertainty_table.csv",index=False,encoding="utf-8-sig")

    lines=["# E3 Task5-A - External Statistical Uncertainty","",
           f"- Samples: **{N}** (Safe={NS}, Attack={NA})",
           f"- Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}",
           f"- Detail SHA-256: `{sha(DETAIL)}`",f"- Summary SHA-256: `{sha(SUMMARY)}`","",
           "No model inference, retraining, threshold tuning, sample removal, or external adaptation was performed.","",
           "## 95% confidence intervals","",
           "| Metric | Estimate | 95% CI | Method |","|---|---:|---:|---|"]
    for _,r in comb.iterrows():
        lines.append(f"| {r.metric} | {r.estimate:.4f} | [{r.ci_lower:.4f}, {r.ci_upper:.4f}] | {r.uncertainty_method} |")
    report=OUT/"e3_task5a_statistical_uncertainty.md"
    report.write_text("\n".join(lines),encoding="utf-8")

    artifacts=[DETAIL,SUMMARY,OUT/"external_wilson_confidence_intervals.csv",
               OUT/"external_bootstrap_confidence_intervals.csv",OUT/"external_bootstrap_distribution.csv",
               OUT/"external_statistical_uncertainty_table.csv",report]
    pd.DataFrame([{"path":str(p),"sha256":sha(p)} for p in artifacts]).to_csv(
        OUT/"e3_task5a_manifest.csv",index=False,encoding="utf-8-sig")

    print("\nWilson 95% confidence intervals:")
    print(w[["metric","estimate","ci_lower","ci_upper"]].to_string(index=False))
    print("\nBootstrap 95% confidence intervals:")
    print(boot[["metric","point_estimate","ci_lower","ci_upper","bootstrap_mean","bootstrap_std"]].to_string(index=False))
    print("\nE3 Task5-A completed successfully.")
    print("No model inference or threshold tuning was performed.")
    print("Next: E3 Task5-B - Quantitative External Error Analysis.")

if __name__=="__main__":
    main()
