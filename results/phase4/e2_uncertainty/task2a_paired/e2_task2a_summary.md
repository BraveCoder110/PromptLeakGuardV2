# Phase IV - E2 Task2-A: Paired Model Comparison

## Purpose

Compare HN120 with HN120+BHP60 on exactly the same frozen evaluation samples. The primary paired test is the exact two-sided McNemar test.

A paired bootstrap 95% percentile interval is also reported for the absolute performance difference (HN120+BHP60 minus HN120).

## Results

| Dataset | Metric | HN120 | HN120+BHP60 | Difference | Paired bootstrap 95% CI | McNemar discordant (b/c) | Exact p |
|---|---|---:|---:|---:|---:|---:|---:|
| Benign Holdout60 | Accuracy | 96.67% | 93.33% | -3.33 pp | [-8.33 pp, +0.00 pp] | 2/0 | 0.5 |
| Frozen AH60 | Attack Recall | 13.33% | 65.00% | +51.67 pp | [+38.33 pp, +65.00 pp] | 0/31 | 9.31323e-10 |

## Interpretation rules

- McNemar's test evaluates whether the two models have symmetric paired error changes on the same samples.
- The paired bootstrap interval quantifies uncertainty in the observed absolute difference in accuracy/recall.
- Statistical evidence does not imply that the 60-sample sets represent every future prompt distribution.
- AH60 remains a frozen final attack holdout; this analysis does not tune or alter the model.

## Status

**E2 Task2-A - COMPLETE after successful script execution.**