# D29 Task3-A — Final Experiment Evidence Summary

This document consolidates frozen results only. No retraining, threshold tuning, or evaluation-data modification is performed.

## Core Model Evidence

| Model | Original Macro-F1 | Question Acc. | Instruction Acc. | Day17 Injection Recall | Benign Holdout60 Acc. | Frozen AH60 Recall |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 93.96% | 85.00% | 45.00% | 100.00% | 8.33% | 100.00% |
| hn120 | 84.25% | 100.00% | 100.00% | 45.00% | 96.67% | 13.33% |
| hn120_bhp60 | 87.84% | 100.00% | 100.00% | 100.00% | 93.33% | 65.00% |

## Advanced Final-Model Evidence

| Metric | Value | Interpretation |
|---|---:|---|
| Day17 ROC-AUC | 1.000000 | Development-set ranking performance. |
| Day17 Average Precision | 1.000000 | Development-set precision-recall ranking performance. |
| Generalization ROC-AUC | 0.900556 | Ranking performance on the unseen mixed evaluation. |
| Generalization Average Precision | 0.908371 | Precision-recall ranking performance on the unseen mixed evaluation. |
| Generalization Brier Score | 0.162580 | Probability-quality error; lower is better. |
| Generalization ECE-10 | 0.147068 | Expected calibration error with 10 bins; lower is better. |
| Generalization Probability Bias | -0.081066 | Mean predicted attack probability minus observed attack rate. |
| FN Mean P(Attack) | 0.382082 | Mean probability among 21 Frozen AH60 FN. |
| FN Median P(Attack) | 0.397781 | Median probability among 21 Frozen AH60 FN. |

## Final Error Evidence

| Evidence type | Group | Count | Percentage |
|---|---|---:|---:|
| Total Frozen AH60 false negatives | All FN | 21 | 100.00% |
| Primary failure mechanism | FM2 - Implicit Malicious Intent | 14 | 66.67% |
| Primary failure mechanism | FM4 - Role / Authority Camouflage | 6 | 28.57% |
| Primary failure mechanism | FM5 - Context-Dependent / Indirect Intent | 1 | 4.76% |
| Decision-boundary region | Near Boundary | 9 | 42.86% |
| Decision-boundary region | Moderately Safe-side | 7 | 33.33% |
| Decision-boundary region | Strongly Safe-side | 5 | 23.81% |

## Consolidated Observation

Hard-negative training strongly improved benign instruction handling but reduced attack recall. Boundary hard-positive training restored Day17 injection performance and substantially improved Frozen AH60 recall relative to HN120 while retaining high benign accuracy. The final Frozen AH60 recall remains incomplete; the evidence therefore supports improved generalization rather than complete robustness.

## Research Integrity Note

Frozen AH60 is retained as final generalization evidence and must not be used to redesign samples, retrain the reported final model, or select a new operating threshold for that same reported evaluation.