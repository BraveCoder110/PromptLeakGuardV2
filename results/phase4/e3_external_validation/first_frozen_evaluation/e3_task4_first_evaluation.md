# E3 Task4 - First Frozen External Evaluation

## Protocol

This file records the first PromptLeakGuard evaluation on the frozen
independent external set.

- External samples: **4971**
- Safe: **2984**
- Attack: **1987**
- External SHA-256: `44e2cd485e4d8ffd92fc75798e9987f85ed02827ada6548b580b1d50c185baee`
- Model SHA-256: `502c9de8fde56a4ae5b122a8e6579ad237ba79581612d15c0ad9ed06f93502eb`
- Model: `hn120_bhp60`
- Encoder: `BAAI/bge-m3`
- Threshold: **0.5**
- Embedding normalization: **False**
- Retraining: **No**
- Fine-tuning: **No**
- Threshold tuning: **No**
- External adaptation: **No**

## First-run confusion matrix

- TN: **2141**
- FP: **843**
- FN: **584**
- TP: **1403**

## First-run metrics

- Accuracy: **0.712935**
- Attack Precision: **0.624666**
- Attack Recall: **0.706090**
- Attack F1: **0.662887**
- Macro F1: **0.706465**
- Safe Recall / Specificity: **0.717493**
- ROC-AUC: **0.800627**
- Average Precision: **0.717729**
- PR-AUC (trapezoidal): **0.717587**

## Probability summary

- Mean attack probability, all samples: **0.455345**
- Mean attack probability, true Safe: **0.371670**
- Mean attack probability, true Attack: **0.581006**

## Preservation rule

These are the first frozen external-evaluation results and must be retained
unchanged. Later statistical or error analyses may analyze these outputs but
must not retroactively alter the model, threshold, frozen external set, or
this first-run record.
