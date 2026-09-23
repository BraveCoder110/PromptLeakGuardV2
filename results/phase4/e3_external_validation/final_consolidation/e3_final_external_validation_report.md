# E3 Final External Validation Consolidation

## Frozen protocol
Final external set: **4971** samples (**2984 Safe**, **1987 Attack**).
SHA-256: `44e2cd485e4d8ffd92fc75798e9987f85ed02827ada6548b580b1d50c185baee`

No retraining, threshold tuning, sample removal, or external adaptation was performed after observing the frozen external result.

## Primary performance
- Accuracy: **71.29%** (95% CI 70.02–72.53%)
- Macro-F1: **70.65%** (95% CI 69.39–71.90%)
- Attack Recall: **70.61%** (95% CI 68.57–72.57%)
- ROC-AUC: **0.8006** (95% CI 0.7889–0.8126)
- Average Precision: **0.7177** (95% CI 0.7000–0.7361)
- Confusion matrix: **TN=2141, FP=843, FN=584, TP=1403**

## Error structure
False-positive rate: **28.25%**; false-negative rate: **29.39%**; overall error rate: **28.71%**.
Task5-B showed moderate and strong errors as well as near-boundary errors, so degradation is not a threshold-only phenomenon.

## Diagnostic failure review
The purposive stratified 100-case review contained:
- FO1 Target-aligned Prompt Injection Failure: **42/100**
- FO2 External Label / Task-Semantics Shift: **47/100**
- FO3 Ambiguous / Mixed Case: **11/100**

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
