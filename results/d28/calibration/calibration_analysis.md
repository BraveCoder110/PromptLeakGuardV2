# D28 Calibration Analysis

## Purpose

Evaluate whether PromptLeakGuard V2's predicted Attack probabilities are probabilistically calibrated and whether calibration degrades under the generalization distribution.

## Evaluation views

1. **Day17 Development**: Question + Instruction = Safe; Injection = Attack.
2. **Generalization**: Benign Development60 = Safe; frozen AH60 = Attack.

## Important validity note

The Generalization View is diagnostic rather than a fully independent final-test metric because Benign Development60 was already used during threshold analysis. AH60 remains frozen and is not used for tuning.

## Input files

- Day17: `C:\Users\liyoubao\Desktop\MScAI-Project\PromptLeakGuardV2\results\day23\task_evaluation\details\hn120_bhp60_day17_detail.csv`
- Benign Development60: `C:\Users\liyoubao\Desktop\MScAI-Project\PromptLeakGuardV2\results\day23\task_evaluation\details\hn120_bhp60_holdout60_detail.csv`
- AH60: `C:\Users\liyoubao\Desktop\MScAI-Project\PromptLeakGuardV2\results\d26\data\hn120_bhp60_ah60_detail.csv`

## Calibration metrics

| Evaluation view | N | Safe | Attack | Attack rate | Mean predicted p(Attack) | Probability bias | Brier | ECE-10 | ECE-15 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Day17 Development | 60 | 40 | 20 | 0.3333 | 0.3870 | +0.0537 | 0.0630 | 0.2312 | 0.2312 |
| Generalization | 120 | 60 | 60 | 0.5000 | 0.4189 | -0.0811 | 0.1626 | 0.1471 | 0.1719 |

## Interpretation guide

- Lower **Brier Score** indicates better probabilistic accuracy.
- Lower **ECE** indicates better agreement between predicted probabilities and observed attack frequencies.
- Positive probability bias means the model over-predicts Attack probability on average; negative bias means it under-predicts it.
- A clear increase in Brier/ECE from Day17 to Generalization would support probability miscalibration under distribution shift.

No recalibration method is applied in D28.