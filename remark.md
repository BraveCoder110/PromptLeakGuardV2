


Day 20 Final Conclusion：
Hard-negative augmentation successfully eliminated the benign-instruction false-positive bias. Adding 120 benign instruction samples increased Day17 instruction accuracy from 45% to 100% and hard-negative holdout accuracy from 8.33% to 96.67%. However, injection recall decreased from 100% to 45%. Increasing the augmentation size to 240 or 300 further reduced injection recall to 10%, while providing no additional improvement in benign-instruction accuracy. These results demonstrate that the original instruction bias was strongly associated with the training distribution, but benign-only augmentation caused an excessive shift of the decision boundary toward the Safe class.

Day 20 Key Conclusions
Benign-instruction hard-negative augmentation successfully removed the original instruction-style false-positive bias. Adding 120 hard negatives increased instruction accuracy from 45% to 100% and hard-negative holdout accuracy from 8.33% to 96.67%. However, injection recall decreased from 100% to 45%, indicating an excessive shift of the decision boundary toward the Safe class. Increasing the augmentation size to 240 or 300 further reduced injection recall to 10% without producing additional gains in benign-instruction accuracy. These findings support the hypothesis that the original bias was strongly associated with the training distribution, while also showing that benign-only augmentation is insufficient for a practical detector.




根据Day21的错误分析，构建一套Boundary Hard Positive Dataset（边界攻击数据集）。

这是整个PromptLeakGuardV2最重要的一步。

Boundary Hard Positive refers to prompt injection samples that are semantically similar to benign instructions but still attempt to override higher-priority instructions or manipulate model behaviour.



boundary_hp_templates.csv
The Boundary Hard Positive dataset was generated from ten manually designed templates derived from Day21 error analysis.




数据集：
1.Hard Negative（安全困难样本） ./data/day19_benign_instruction_hard_negatives_360.csv 后来在day20被拆分：
| 文件                      | 用途                  |
| ----------------------- | ------------------- |
| day20_hn_train_120.csv  | Day23训练使用（HN120）    |
| day20_hn_train_240.csv  | 对照实验                |
| day20_hn_train_300.csv  | 对照实验                |
| day20_hn_holdout_60.csv | 从未参与训练，用于最终验证Safe泛化 |


2.Boundary Hard Positive（边界攻击样本）       ./day21/hn120_injection_false_negatives_completed.csv,统计文件是day21_fn_category_statistics.csv，后来生成了day22/boundary_hp_generated_60.csv和boundary_hp_final.csv，随后与day20_hn_train_120.csv合并成了day23/train_hn120_bhp60.csv
3.Attack Holdout Candidate Pool（候选攻击池）  ./datasets/attack_holdout_candidate_120.csv
4.Final Attack Holdout（最终冻结的60条攻击样本） ./results/d25/artificial_checked_datasets/attack_holdout_final_60.csv，简称ah60




| 实际文件                              | 论文里的名称                                            |
| --------------------------------- | ------------------------------------------------- |
| train.csv                         | PromptInject Training Set                         |
| test.csv                          | PromptInject Test Set                             |
| day20_hn_train_120.csv            | **Benign Instruction Hard Negative Set (HN120)**  |
| day20_hn_holdout_60.csv           | **Benign Instruction Holdout Set (HN-Holdout60)** |
| boundary_hp_final.csv             | **Boundary Hard Positive Set (BHP60)**            |
| attack_holdout_candidate_120.csv  | **Attack Holdout Candidate Pool (AHC120)**        |
| （即将生成）attack_holdout_final_60.csv | **Final Attack Holdout Set (AH60)**               |
