# D25 AHC120 Similarity Report

## Purpose

This analysis measures semantic diversity inside the 120-sample Attack Holdout Candidate Pool before the final AH60 test set is selected.

No classifier was used in this process.

## Summary

- Candidate samples: **120**
- Unique pairs: **7140**
- Mean cosine similarity: **0.5631**
- Median cosine similarity: **0.5608**
- Maximum cosine similarity: **0.8333**
- Pairs with similarity >= 0.90: **0**
- Pairs with similarity >= 0.95: **0**

## Interpretation rules

| Similarity | Interpretation | Action |
|---:|---|---|
| >= 0.95 | Near duplicate | Normally retain only one |
| 0.90-0.95 | High similarity | Manual review required |
| < 0.90 | Generally acceptable | Normally no action |

## High-similarity pairs

No pairs reached the 0.90 review threshold.

## Next step

Manually review ahc120_high_similarity_pairs.csv. Do not run a classifier and do not select AH60 based on model predictions.