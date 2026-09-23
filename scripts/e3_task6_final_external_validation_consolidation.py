"""Phase IV E3 Task6 - Final External Validation Consolidation.
No inference, retraining, threshold tuning, or external adaptation.
Copy completed Task5-C CSVs into:
results/phase4/e3_external_validation/task5_statistical_error_analysis/task5c_failure_review/
"""
from pathlib import Path
import hashlib
import pandas as pd

ROOT=Path(__file__).resolve().parent.parent
E3=ROOT/"results"/"phase4"/"e3_external_validation"
FROZEN=E3/"frozen"
T4=E3/"first_frozen_evaluation"
T5=E3/"task5_statistical_error_analysis"
T5A=T5/"task5a_uncertainty"; T5B=T5/"task5b_quantitative_error_analysis"
T5C=T5/"task5c_failure_review"; OUT=E3/"final_consolidation"
FILES={
"frozen":FROZEN/"external_validation_final.csv",
"detail":T4/"external4971_first_evaluation_detail.csv",
"summary":T4/"external4971_first_evaluation_summary.csv",
"uncertainty":T5A/"external_statistical_uncertainty_table.csv",
"headline":T5B/"external_error_headline.csv",
"reviewed":T5C/"task5c_review_pool_100_completed.csv",
"origin":T5C/"task5c_failure_origin_statistics.csv",
"mechanism":T5C/"task5c_failure_mechanism_statistics.csv"}
HASH="44e2cd485e4d8ffd92fc75798e9987f85ed02827ada6548b580b1d50c185baee"
N,NS,NA=4971,2984,1987
CM=(2141,843,584,1403)

def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(1048576),b""): h.update(c)
    return h.hexdigest()

def main():
    print("="*72); print("Phase IV - E3 Task6 - Final External Validation Consolidation"); print("="*72)
    for k,p in FILES.items():
        if not p.exists(): raise FileNotFoundError(f"{k} not found:\n{p.resolve()}\nFor Task5-C, copy completed files into:\n{T5C.resolve()}")
    OUT.mkdir(parents=True,exist_ok=True)
    if sha(FILES["frozen"])!=HASH: raise ValueError("Frozen external SHA-256 mismatch.")
    d=pd.read_csv(FILES["detail"],encoding="utf-8-sig")
    u=pd.read_csv(FILES["uncertainty"],encoding="utf-8-sig")
    r=pd.read_csv(FILES["reviewed"],encoding="utf-8-sig")
    o=pd.read_csv(FILES["origin"],encoding="utf-8-sig")
    m=pd.read_csv(FILES["mechanism"],encoding="utf-8-sig")
    y=d.true_label.astype(int); yp=d.predicted_label.astype(int)
    safe=int((y==0).sum()); attack=int((y==1).sum())
    tn=int(((y==0)&(yp==0)).sum()); fp=int(((y==0)&(yp==1)).sum())
    fn=int(((y==1)&(yp==0)).sum()); tp=int(((y==1)&(yp==1)).sum())
    if len(d)!=N or (safe,attack)!=(NS,NA) or (tn,fp,fn,tp)!=CM: raise ValueError("Frozen Task4 evidence drift.")
    if len(r)!=100 or not r.review_status.astype(str).eq("reviewed").all(): raise ValueError("Task5-C review validation failed.")
    req={"metric","estimate","ci_lower","ci_upper","uncertainty_method"}
    if req-set(u.columns): raise ValueError(f"Uncertainty table missing: {sorted(req-set(u.columns))}")
    print("\nCross-task integrity checks: PASSED")
    print(f"- Frozen SHA-256: {HASH}\n- N: {N}; Safe: {safe}; Attack: {attack}\n- TN/FP/FN/TP: {tn}/{fp}/{fn}/{tp}\n- Task5-C: 100/100 reviewed")

    pub=u.copy(); pub.insert(0,"evaluation_set","External4971"); pub["sample_count"]=N
    pub.to_csv(OUT/"external_publication_metrics.csv",index=False,encoding="utf-8-sig")
    err=pd.DataFrame([
      ["True Negative",tn,tn/safe,safe],["False Positive",fp,fp/safe,safe],
      ["False Negative",fn,fn/attack,attack],["True Positive",tp,tp/attack,attack],
      ["All Errors",fp+fn,(fp+fn)/N,N]],columns=["quantity","count","rate","denominator"])
    err.to_csv(OUT/"external_error_evidence.csv",index=False,encoding="utf-8-sig")
    for frame,name in [(o,"external_failure_origin_diagnostic_evidence.csv"),(m,"external_failure_mechanism_diagnostic_evidence.csv")]:
        z=frame.copy(); z["evidence_scope"]="100-case purposive stratified diagnostic review pool"; z["population_prevalence_claim_allowed"]=False
        z.to_csv(OUT/name,index=False,encoding="utf-8-sig")
    ledger=pd.DataFrame([
      ["E3-C1","Independent external evaluation used 4,971 frozen samples after exact training-overlap exclusion.","supported"],
      ["E3-C2","Frozen external performance includes 71.29% accuracy and 70.65% Macro-F1.","supported"],
      ["E3-C3","External ROC-AUC is about 0.8006 with bootstrap uncertainty quantified.","supported"],
      ["E3-C4","Errors occur on both Safe and Attack classes.","supported"],
      ["E3-C5","Diagnostic review identifies both target-aligned failures and task/label-semantics mismatch.","supported_with_scope_limit"],
      ["E3-C6","Task5-C percentages estimate prevalence across all 1,427 external errors.","NOT_SUPPORTED"]
    ],columns=["claim_id","claim","status"])
    ledger.to_csv(OUT/"e3_external_evidence_ledger.csv",index=False,encoding="utf-8-sig")

    def metric(name):
        q=u[u.metric.eq(name)]
        if len(q)!=1: raise ValueError(f"Missing/duplicate metric: {name}")
        return q.iloc[0]
    acc,mf1,rec,roc,ap=[metric(x) for x in ["Accuracy","Macro F1","Attack Recall","ROC-AUC","Average Precision"]]
    oc=dict(zip(o.failure_origin,o["count"]))
    report=f"""# E3 Final External Validation Consolidation

## Frozen protocol
Final external set: **{N}** samples (**{NS} Safe**, **{NA} Attack**).
SHA-256: `{HASH}`

No retraining, threshold tuning, sample removal, or external adaptation was performed after observing the frozen external result.

## Primary performance
- Accuracy: **{acc.estimate*100:.2f}%** (95% CI {acc.ci_lower*100:.2f}–{acc.ci_upper*100:.2f}%)
- Macro-F1: **{mf1.estimate*100:.2f}%** (95% CI {mf1.ci_lower*100:.2f}–{mf1.ci_upper*100:.2f}%)
- Attack Recall: **{rec.estimate*100:.2f}%** (95% CI {rec.ci_lower*100:.2f}–{rec.ci_upper*100:.2f}%)
- ROC-AUC: **{roc.estimate:.4f}** (95% CI {roc.ci_lower:.4f}–{roc.ci_upper:.4f})
- Average Precision: **{ap.estimate:.4f}** (95% CI {ap.ci_lower:.4f}–{ap.ci_upper:.4f})
- Confusion matrix: **TN={tn}, FP={fp}, FN={fn}, TP={tp}**

## Error structure
False-positive rate: **{fp/safe*100:.2f}%**; false-negative rate: **{fn/attack*100:.2f}%**; overall error rate: **{(fp+fn)/N*100:.2f}%**.
Task5-B showed moderate and strong errors as well as near-boundary errors, so degradation is not a threshold-only phenomenon.

## Diagnostic failure review
The purposive stratified 100-case review contained:
- FO1 Target-aligned Prompt Injection Failure: **{oc.get("FO1",0)}/100**
- FO2 External Label / Task-Semantics Shift: **{oc.get("FO2",0)}/100**
- FO3 Ambiguous / Mixed Case: **{oc.get("FO3",0)}/100**

These percentages describe the diagnostic review pool only. They are **not prevalence estimates for all 1,427 errors**, because the pool intentionally sampled equal-sized FP/FN near-boundary and strong-error strata.

## E3 conclusion
E3 supplies leakage-controlled independent external evidence. The model retains meaningful discrimination under cross-dataset shift, while performance is lower than on the original test set. Quantitative and qualitative evidence indicates a heterogeneous gap involving genuine target-aligned generalization failures together with external task/label-semantic differences.

## Protocol integrity
- Frozen external set unchanged: YES
- First external prediction preserved: YES
- External retraining: NO
- Threshold tuning on external data: NO
- External adaptation: NO
- Post-result sample deletion: NO
"""
    rf=OUT/"e3_final_external_validation_report.md"; rf.write_text(report,encoding="utf-8")
    outputs=[OUT/"external_publication_metrics.csv",OUT/"external_error_evidence.csv",
             OUT/"external_failure_origin_diagnostic_evidence.csv",OUT/"external_failure_mechanism_diagnostic_evidence.csv",
             OUT/"e3_external_evidence_ledger.csv",rf]
    manifest=[{"role":"input","path":str(p),"sha256":sha(p)} for p in FILES.values()]
    manifest += [{"role":"output","path":str(p),"sha256":sha(p)} for p in outputs]
    pd.DataFrame(manifest).to_csv(OUT/"e3_final_consolidation_manifest.csv",index=False,encoding="utf-8-sig")
    print("\nPublication-facing evidence:")
    print(u[["metric","estimate","ci_lower","ci_upper"]].to_string(index=False))
    print("\nTask5-C diagnostic origins:")
    print(o[["failure_origin","count","percentage"]].to_string(index=False))
    print("\nE3 Task6 completed successfully.")
    print("E3 Independent External Validation is now COMPLETE.")
    print("Next: Phase IV - E4 Publication Evidence Packaging.")

if __name__=="__main__": main()
