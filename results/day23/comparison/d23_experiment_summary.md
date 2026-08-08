# Day23 Experiment Summary

## Research question

Can Boundary Hard Positive augmentation recover attack recall lost after Hard Negative augmentation while preserving benign-instruction robustness?

## Core results

| Model       | Original Macro F1   | Question Accuracy   | Instruction Accuracy   | Injection Recall   | Holdout60 Accuracy   |   Holdout60 FP |
|:------------|:--------------------|:--------------------|:-----------------------|:-------------------|:---------------------|---------------:|
| baseline    | 93.96%              | 85.00%              | 45.00%                 | 100.00%            | 8.33%                |             55 |
| hn120       | 84.25%              | 100.00%             | 100.00%                | 45.00%             | 96.67%               |              2 |
| hn120_bhp60 | 87.84%              | 100.00%             | 100.00%                | 100.00%            | 93.33%               |              4 |

## Main finding

The HN120+BHP60 model achieved 100.00% Instruction Accuracy, 100.00% Injection Recall, and 93.33% Holdout60 Accuracy.

Compared with HN120, Injection Recall changed by +55.00 percentage points, Original Macro F1 changed by +3.59 percentage points, and Holdout60 Accuracy changed by -3.33 percentage points.

The predefined Day23 success criteria were met.

## Interpretation

Boundary Hard Positive augmentation successfully restored the model's ability to detect injection-like attacks in the Day17 development set without sacrificing Question or Instruction accuracy. The main trade-off was a small decline in Holdout60 accuracy and an increase in false positives.

## Important validity note

Day17 was used during prior error analysis and Boundary Hard Positive design. Therefore, it should be treated as a development/error-analysis set rather than a fully unseen final test set. A new unseen injection holdout is still required for the final paper evaluation.
