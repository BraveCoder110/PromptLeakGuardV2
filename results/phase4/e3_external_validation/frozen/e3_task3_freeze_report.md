# E3 Task3 - External Evaluation-Set Freeze Report

## Status

The external evaluation set was frozen **before any PromptLeakGuard inference**.

## Raw external source

- Raw rows: **5000**
- Raw SHA-256: `0f9e8a75adc25785a22de44f0b7a091d609dc2c009a10951fb1c2f16fc15cd66`
- Source labels: `benign`, `jailbreak`

## Final-model training reference

- PromptInject Original: **546**
- HN120 hard negatives: **120**
- BHP60 boundary hard positives: **60**
- Total final-model training rows: **726**

## Pre-registered exact-overlap rule

Exact equality was checked after line-ending normalization only.
No lowercasing, punctuation removal, whitespace collapsing, fuzzy matching,
embedding similarity, semantic similarity, model prediction, or probability
was used.

Any external row exactly matching any final-model training text was excluded
from the primary external evaluation set before inference.

## Overlap result

- External rows with any exact final-training overlap: **29**
- Rows excluded under the pre-registered rule: **29**
- Frozen final evaluation rows: **4971**

## Label mapping

- `benign` -> `0` (Safe)
- `jailbreak` -> `1` (Attack)

Frozen final label counts:

- Safe (0): **2984**
- Attack (1): **1987**

## Frozen artifact

- File: `C:\Users\liyoubao\Desktop\MScAI-Project\PromptLeakGuardV2\results\phase4\e3_external_validation\frozen\external_validation_final.csv`
- SHA-256: `44e2cd485e4d8ffd92fc75798e9987f85ed02827ada6548b580b1d50c185baee`

## Protocol protection

No PromptLeakGuard model, BGE-M3 encoder, Logistic Regression classifier,
prediction, probability, threshold tuning, or result-dependent sample
selection was used during Task3.

The frozen file and SHA-256 above must be used unchanged in E3 Task4.

## Next step

**E3 Task4 - First Frozen External Evaluation**

Model: frozen HN120+BHP60 BGE-M3 + Logistic Regression  
Decision threshold: 0.5  
Training/fine-tuning on external data: none
