# D29 Task1 - Final Error Set

## Purpose

Create a frozen analysis copy of the final HN120+BHP60 evaluation on AH60.

No model retraining, threshold tuning, sample deletion, or AH60 modification was performed.

## Input

- `C:\Users\liyoubao\Desktop\MScAI-Project\PromptLeakGuardV2\results\d26\data\hn120_bhp60_ah60_detail.csv`

## Core result

- Total AH60 samples: **60**
- True Positives: **39**
- False Negatives: **21**
- Attack Recall: **65.00%**

## Attack probability

- TP mean probability: **0.6378**
- FN mean probability: **0.3821**
- FN median probability: **0.3978**
- FN probability range: **0.2501 - 0.4807**

## D29 Task2 preparation

`ah60_error_analysis_base.csv` contains empty manual-analysis columns for the final failure-mechanism taxonomy.

The original Day26 detail file must remain unchanged.