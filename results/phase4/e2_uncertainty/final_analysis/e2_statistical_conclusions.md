# Phase IV - E2 Final Statistical Conclusions

## Scope

E2 quantified uncertainty around the frozen PromptLeakGuard evaluation results without retraining models, changing the decision threshold, modifying AH60, or performing post-hoc model selection.

## 1. Final-model absolute performance uncertainty

- Benign Holdout60 accuracy: **93.33% [84.07%, 97.38%]** (56/60).
- Frozen AH60 attack recall: **65.00% [52.36%, 75.83%]** (39/60).

## 2. Paired augmentation effect: HN120+BHP60 versus HN120

- Benign Holdout60: 96.67% to 93.33%; difference -3.33 pp; paired bootstrap 95% CI [-8.33, +0.00] pp; exact McNemar p=0.5.
- Frozen AH60: 13.33% to 65.00%; difference +51.67 pp; paired bootstrap 95% CI [+38.33, +65.00] pp; exact McNemar p=9.31323e-10.

## 3. Threshold-independent ranking uncertainty

- ROC-AUC: **0.9006 [0.8439, 0.9481]**.
- Average Precision: **0.9084 [0.8571, 0.9527]**.
- PR-AUC (trapezoidal): **0.9076 [0.8543, 0.9520]**.

## 4. Publication interpretation

The frozen evidence supports a large paired recovery in AH60 attack recall after adding BHP60 to HN120, while the observed Benign Holdout60 accuracy reduction is small and was not statistically significant under the exact paired McNemar test.
The ranking metrics remain strong under stratified bootstrap uncertainty analysis, indicating that the 0.5-threshold recall result should be interpreted separately from threshold-independent ranking quality.
All conclusions remain conditional on the evaluated frozen sample sets and should not be interpreted as guarantees for arbitrary future prompt distributions.

## E2 status

**E2 Statistical Uncertainty Analysis: COMPLETE.**

Next planned publication-readiness node: **E3 Independent External Validation**.