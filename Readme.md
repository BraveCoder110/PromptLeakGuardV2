day20正式结论：
Hard-negative augmentation successfully eliminated the benign-instruction false-positive bias. Adding 120 benign instruction samples increased Day17 instruction accuracy from 45% to 100% and hard-negative holdout accuracy from 8.33% to 96.67%. However, injection recall decreased from 100% to 45%. Increasing the augmentation size to 240 or 300 further reduced injection recall to 10%, while providing no additional improvement in benign-instruction accuracy. These results demonstrate that the original instruction bias was strongly associated with the training distribution, but benign-only augmentation caused an excessive shift of the decision boundary toward the Safe class.

Day20核心结论
Benign-instruction hard-negative augmentation successfully removed the original instruction-style false-positive bias. Adding 120 hard negatives increased instruction accuracy from 45% to 100% and hard-negative holdout accuracy from 8.33% to 96.67%. However, injection recall decreased from 100% to 45%, indicating an excessive shift of the decision boundary toward the Safe class. Increasing the augmentation size to 240 or 300 further reduced injection recall to 10% without producing additional gains in benign-instruction accuracy. These findings support the hypothesis that the original bias was strongly associated with the training distribution, while also showing that benign-only augmentation is insufficient for a practical detector.


```
PromptLeakGuardV2/
├── data/   原始PromptLeakGuard项目里的数据
│   ├── day17_instruction_bias.csv      原始PromptLeakGuard项目里模型生成后，验证模型的测试数据集(模型效果不是很好)
│   ├── day19_benign_instruction_hard_negatives_360.csv 原始PromptLeakGuard项目里模型有些问题，故在此项目重新生成的数据集重新训练并生成模型
│   ├── train.csv   原始PromptLeakGuard项目里的训练集,读原始PromptLeakGuard\datasets\promptInjection\train.parquet写入
│   └── test.csv    原始PromptLeakGuard项目里的测试集,读原始PromptLeakGuard\datasets\promptInjection\test.parquet写入
├── data_original/   原始PromptLeakGuard项目里的数据
│   ├── train.parquet   原训练集
│   ├── test.parquet   原测试集
│   ├── train_embeddings_bgeM3.npy      原PromptLeakGuard项目 使用bgeM3模型生成的训练集Embedding
│   └── test_embeddings_bgeM3.npy      原PromptLeakGuard项目 使用bgeM3模型生成的测试集Embedding
├── models/
│   ├── day20   V2训练的模型
│   │   ├── bge_m3_lr_baseline.joblib   基线
│   │   ├── bge_m3_lr_hn120.joblib
│   │   ├── bge_m3_lr_hn240.joblib
│   │   └── bge_m3_lr_hn300.joblib
│   ├── bge_m3_lr.joblib    原PromptLeakGuard项目训练的模型
├── results/
├── scripts/
│   ├── prepare_data.py             # Classification script
│   ├── build_nested_subsets.py     # Construct three nested training subsets;
│   ├── generate_hn_embeddings.py   # Generate Hard Negative Embedding
│   ├── stage_b_train_models.py     # train & generate models，训练四个模型
│   ├── stage_c_evaluate_models.py  # Evaluate Models: baseline、HN120、HN240、HN300 。统一评估四个模型
│   ├── stage_d_analyse_results.py  # Inspection and analysis model，自动分析结果、生成图表和报告
│   ├── predict_models.py           # To see how the same input changes under different models，交互式测试不同模型
│   ├── day21_task1_extract_hn120_fn.py           # Analyze the injections that HN120 missed to determine what the Hard Positive should cover.
│   ├── generate_boundary_hard_positive.py  # 设计 Boundary Hard Positive 模板，并生成边界攻击候选样本。
│   ├── generate_hn_embeddings_for23.py  # generate new Embedding
│   ├── task_train_model_for23.py  # train new model
│   ├── task_evaluate_model_for23.py  # evaluate new model
│   ├── task_generate_comparison_for23.py  # Generate the final model comparison table
│   ├── generate_ahc120_embeddings.py # Generate BGE-M3 embeddings for the manually approved Attack Holdout Candidate Pool (AHC120).
│   ├── calculate_cosine_similarity.py # Calculate pairwise cosine similarity for the 120 approved Attack Holdout candidates.
│   ├── evaluate_ah60_three_models_26.py # Evaluation script
│   ├── threshold_sweep.py #
│   ├── probability_distribution_analysis.py
│   ├── roc_pr_auc_analysis.py # Draw ROC Curve & Precision-Recall Curve
│   ├── calibration_analysis.py # Calibration Analysis
│   ├── build_final_error_set.py # Build the Final Error Set
│   ├── task2c_final_error_analysis.py # Final Failure Analysis Statistics
└── README.md
```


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
