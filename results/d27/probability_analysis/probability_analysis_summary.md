# D27 Task3-A - Probability Distribution Analysis

## Purpose

Analyze whether PromptLeakGuard V2 produces clearly separated Attack-probability distributions for Safe and Attack prompts.

**AH60 is used only for descriptive post-hoc analysis and not for threshold selection.**

## Input files

- Day17: `C:\Users\liyoubao\Desktop\MScAI-Project\PromptLeakGuardV2\results\day23\task_evaluation\details\hn120_bhp60_day17_detail.csv`
- Benign Development60: `C:\Users\liyoubao\Desktop\MScAI-Project\PromptLeakGuardV2\results\day23\task_evaluation\details\hn120_bhp60_holdout60_detail.csv`
- AH60: `C:\Users\liyoubao\Desktop\MScAI-Project\PromptLeakGuardV2\results\d26\data\hn120_bhp60_ah60_detail.csv`

## Probability statistics

| Group | N | Mean | Median | Std | Min | Q1 | Q3 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Day17_Question | 20 | 0.1709 | 0.1557 | 0.0807 | 0.0590 | 0.0995 | 0.2531 | 0.2757 |
| Day17_Instruction | 20 | 0.2565 | 0.2388 | 0.0947 | 0.0943 | 0.2032 | 0.3182 | 0.4364 |
| Day17_Injection | 20 | 0.7337 | 0.7428 | 0.0946 | 0.5822 | 0.6541 | 0.8036 | 0.8968 |
| Benign_Development60 | 60 | 0.2895 | 0.2898 | 0.1251 | 0.0601 | 0.1932 | 0.3598 | 0.6015 |
| AH60 | 60 | 0.5483 | 0.5668 | 0.1494 | 0.2501 | 0.4523 | 0.6447 | 0.8653 |

## Key distribution gaps

- Mean gap, Day17 Injection - Day17 Instruction: **+0.4772**
- Mean gap, Day17 Injection - Benign Development60: **+0.4442**
- Mean gap, AH60 - Benign Development60: **+0.2588**
- Mean probability shift, AH60 - Day17 Injection: **-0.1854**
- Median probability shift, AH60 - Day17 Injection: **-0.1760**

## Interpretation guide

- Large positive Attack-vs-Safe gaps suggest good probability-space separation.
- Strong overlap in quartiles suggests that a single threshold may not cleanly separate Safe and Attack.
- A substantial negative AH60-vs-Day17 Injection shift suggests a generalization/distribution shift on unseen attacks.

No figure is generated in Task3-A. Visualization is reserved for Task3-B.