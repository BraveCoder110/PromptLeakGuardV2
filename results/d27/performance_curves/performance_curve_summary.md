# D27 ROC / Precision-Recall / AUC Analysis

## Purpose

Evaluate score-ranking and class-discrimination ability independently of one threshold.

## Evaluation views

1. **Day17 Development View**: Question + Instruction = Safe; Injection = Attack.
2. **Generalization View**: Benign Development60 = Safe; frozen AH60 = Attack.

## Important validity note

The Generalization View is diagnostic rather than a fully independent final test metric because Benign Development60 was used during threshold analysis. AH60 remains frozen and is not used for threshold tuning.

## Metrics

| Evaluation view | N | Safe | Attack | AUROC | AP | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Day17 Development | 60 | 40 | 20 | 1.0000 | 1.0000 | 1.0000 |
| Generalization | 120 | 60 | 60 | 0.9006 | 0.9084 | 0.9076 |

AUROC measures ranking discrimination across all thresholds.
Average Precision summarizes the precision-recall trade-off.
A drop from Day17 to the Generalization View supports the distribution-shift finding.

No threshold is selected or tuned in this task.