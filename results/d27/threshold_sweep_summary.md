# D27 Task1 - Threshold Sweep Summary

## Purpose

Evaluate the sensitivity of PromptLeakGuard V2 to the classification threshold without retraining the model.

**AH60 was not used in this analysis.**

## Input files

- Day17 detail: `C:\Users\liyoubao\Desktop\MScAI-Project\PromptLeakGuardV2\results\day23\task_evaluation\details\hn120_bhp60_day17_detail.csv`
- Benign Development60 detail: `C:\Users\liyoubao\Desktop\MScAI-Project\PromptLeakGuardV2\results\day23\task_evaluation\details\hn120_bhp60_holdout60_detail.csv`

## Thresholds tested

`0.20, 0.25, 0.30, ..., 0.70`

## Important rule

This Task1 report does not choose the final threshold. Threshold selection must follow the predeclared rule in D27 Task2.

## Diagnostic best balanced score

- Threshold: **0.55**
- Question Accuracy: **100.00%**
- Instruction Accuracy: **100.00%**
- Injection Recall: **100.00%**
- Benign Dev Accuracy: **96.67%**

The row above is diagnostic only and must not override the predeclared threshold-selection rule.