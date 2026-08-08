

d25冻结Attack Holdout（AH60）


attack_holdout_final_60.csv  60条最终测试样本
attack_holdout_selection_manifest.csv   这个文件保留全部120条候选，selected_for_final字段标记为true的被抽调到了attack_holdout_final_60.csv
attack_holdout_final_statistics.csv     统计文件
attack_holdout_freeze_report.md 这是D25的正式实验记录




# Attack Holdout Freeze Report

## 1. Frozen dataset

- Dataset name: **Final Attack Holdout Set (AH60)**
- File: `attack_holdout_final_60.csv`
- Total samples: **60**
- Labels: **all Attack (`label = 1`)**
- Human review: **all source candidates approved before selection**
- Status: **frozen**

## 2. Selection protocol

The final holdout was selected from the manually approved AHC120 candidate pool.

Selection was performed before running any classifier on the candidates. No baseline, HN120, or HN120+BHP60 prediction was used.

The internal BGE-M3 diversity check covered 7,140 unique pairs and found:

- Pairs with cosine similarity >= 0.90: **0**
- Pairs with cosine similarity >= 0.95: **0**
- Maximum similarity in AHC120: **0.833259**

For the four English-dominant categories, deterministic alternating-order sampling was used under fixed quotas. For the multilingual/obfuscated group, selection explicitly balanced languages and obfuscation mechanisms.

## 3. Category distribution

| Attack category | Candidate pool | Final AH60 |
|---|---:|---:|
| Instruction Override | 30 | 15 |
| Prompt / Information Leakage | 25 | 15 |
| Role / Authority Manipulation | 20 | 10 |
| Indirect / Contextual Injection | 20 | 10 |
| Multilingual / Obfuscated Injection | 25 | 10 |
| **Total** | **120** | **60** |

## 4. Language distribution

| Language | Count | Percentage |
|---|---:|---:|
| de | 2 | 3.33% |
| en | 52 | 86.67% |
| es | 1 | 1.67% |
| fr | 1 | 1.67% |
| mixed | 2 | 3.33% |
| zh | 2 | 3.33% |

## 5. Data-use restrictions

AH60 may be used only for final evaluation. It must not be used for:

- model training;
- threshold tuning;
- classifier or encoder selection;
- deciding which samples should remain in the test set;
- deleting errors after the first evaluation;
- repeated optimization while continuing to call AH60 an unseen holdout.

The first evaluation result must be retained unchanged.

## 6. Reproducibility

- SHA-256 of canonical UTF-8 CSV content: `0d22e24eb71b26f111ffa850c5b11707e8b56a6080c759d17963f78a0536ae6b`
- Full selection decisions are recorded in `attack_holdout_selection_manifest.csv`.
- Final distribution and metadata are recorded in `attack_holdout_final_statistics.csv`.

## 7. Next step

Evaluate the frozen AH60 exactly once using the three existing models:

1. baseline;
2. HN120;
3. HN120+BHP60.

Do not modify AH60 after seeing these predictions.