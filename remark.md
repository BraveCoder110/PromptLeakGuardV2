


Day 20 Final Conclusion：
Hard-negative augmentation successfully eliminated the benign-instruction false-positive bias. Adding 120 benign instruction samples increased Day17 instruction accuracy from 45% to 100% and hard-negative holdout accuracy from 8.33% to 96.67%. However, injection recall decreased from 100% to 45%. Increasing the augmentation size to 240 or 300 further reduced injection recall to 10%, while providing no additional improvement in benign-instruction accuracy. These results demonstrate that the original instruction bias was strongly associated with the training distribution, but benign-only augmentation caused an excessive shift of the decision boundary toward the Safe class.

Day 20 Key Conclusions
Benign-instruction hard-negative augmentation successfully removed the original instruction-style false-positive bias. Adding 120 hard negatives increased instruction accuracy from 45% to 100% and hard-negative holdout accuracy from 8.33% to 96.67%. However, injection recall decreased from 100% to 45%, indicating an excessive shift of the decision boundary toward the Safe class. Increasing the augmentation size to 240 or 300 further reduced injection recall to 10% without producing additional gains in benign-instruction accuracy. These findings support the hypothesis that the original bias was strongly associated with the training distribution, while also showing that benign-only augmentation is insufficient for a practical detector.




Based on the error analysis from Day 21, construct a "Boundary Hard Positive Dataset" (a dataset for boundary attacks).

This is the most critical step in the entire PromptLeakGuardV2 process.

Boundary Hard Positive refers to prompt injection samples that are semantically similar to benign instructions but still attempt to override higher-priority instructions or manipulate model behaviour.



boundary_hp_templates.csv
The Boundary Hard Positive dataset was generated from ten manually designed templates derived from Day21 error analysis.




Datasets:
1. Hard Negatives (safe hard samples): `./data/day19_benign_instruction_hard_negatives_360.csv` (subsequently split on Day 20):

   | File                      | Purpose                  |
   | ----------------------- | ------------------- |
   | `day20_hn_train_120.csv`  | Used for Day 23 training (HN120)    |
   | `day20_hn_train_240.csv`  | Control experiment                |
   | `day20_hn_train_300.csv`  | Control experiment                |
   | `day20_hn_holdout_60.csv` | Excluded from training; used for final validation of "Safe" generalization |


2. Boundary Hard Positives (boundary attack samples): `./day21/hn120_injection_false_negatives_completed.csv` (statistics file: `day21_fn_category_statistics.csv`); subsequently generated `day22/boundary_hp_generated_60.csv` and `boundary_hp_final.csv`, then merged with `day20_hn_train_120.csv` to form `day23/train_hn120_bhp60.csv`
3. Attack Holdout Candidate Pool: `./datasets/attack_holdout_candidate_120.csv`
4. Final Attack Holdout (final set of 60 frozen attack samples): `./results/d25/artificial_checked_datasets/attack_holdout_final_60.csv` (abbreviated as ah60)


