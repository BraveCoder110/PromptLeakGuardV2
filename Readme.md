Python Version：3.14
The model generated in Version 1 performed is not good during the subsequent generalization validation phase; furthermore, the initial directory structure lacked clarity. Consequently, an upgrade to Version 2 was undertaken here.

---

```
PromptLeakGuardV2/
├── data/   Data from the original PromptLeakGuard project
│   ├── day17_instruction_bias.csv      #The test dataset used to validate the model after generation in the original PromptLeakGuard project (where the model's performance was not particularly good).
│   ├── day19_benign_instruction_hard_negatives_360.csv #Due to issues with the model in the original PromptLeakGuard project, I have retrained and generated a new model using a dataset recreated within this project.
│   ├── train.csv   #Read the training set from the original PromptLeakGuard project (specifically `PromptLeakGuard\datasets\promptInjection\train.parquet`) and write it out.
│   └── test.csv    #Read the test set from the original PromptLeakGuard project (specifically `PromptLeakGuard/datasets/promptInjection/test.parquet`) and write it out.
├── data_original/   #Data from the original PromptLeakGuard project
│   ├── train.parquet   #Original training set
│   ├── test.parquet   #Original test set
│   ├── train_embeddings_bgeM3.npy      #Embeddings for the training set, generated using the bge-m3 model for the original PromptLeakGuard project.
│   └── test_embeddings_bgeM3.npy      #Embeddings for the test set generated using the bge-m3 model for the original PromptLeakGuard project.
├── models/
│   ├── day20   #Model trained using V2
│   │   ├── bge_m3_lr_baseline.joblib   #baseline
│   │   ├── bge_m3_lr_hn120.joblib
│   │   ├── bge_m3_lr_hn240.joblib
│   │   └── bge_m3_lr_hn300.joblib
│   ├── bge_m3_lr.joblib    #The model trained by the original PromptLeakGuard project
├── results/
├── scripts/
│   ├── prepare_data.py             # Classification script
│   ├── build_nested_subsets.py     # Construct three nested training subsets;
│   ├── generate_hn_embeddings.py   # Generate Hard Negative Embedding
│   ├── stage_b_train_models.py     # train & generate models，Train four models.
│   ├── stage_c_evaluate_models.py  # Evaluate Models: baseline、HN120、HN240、HN300 。Uniformly evaluate the four models.
│   ├── stage_d_analyse_results.py  # Inspection and analysis model，Automatically analyze results and generate charts and reports.
│   ├── predict_models.py           # To see how the same input changes under different models, interactively test different models.
│   ├── day21_task1_extract_hn120_fn.py           # Analyze the injections that HN120 missed to determine what the Hard Positive should cover.
│   ├── generate_boundary_hard_positive.py  # Design boundary hard-positive templates and generate candidate samples for boundary attacks.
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
│   ├── final_research_consolidation.py # Final Research Consolidation
│   ├── build_bhp60_only_training_set.py # Build the BHP60-only training set  experience startt
│   ├── generate_bhp60_only_embeddings.py # Generate BGE-M3 embeddings for the BHP60-only ablation training set.
│   ├── train_bhp60_only_lr.py # Train the BHP60-only Logistic Regression ablation model.
│   ├── evaluate_bhp60_only.py # Evaluate the BHP60-only ablation model on the same three datasets used in Day23.
│   ├── evaluate_bhp60_only_ah60.py # Evaluate the frozen BHP60-only ablation model on the already-frozen AH60.
│   ├── e1_four_model_ablation_analysis.py #Final Four-Model Ablation Consolidation
│   ├── e2_task1_binomial_confidence_intervals.py # 95% Confidence Intervals for Core Proportions
│   ├── e2_task2a_paired_model_comparison.py # Paired Model Comparison: HN120 vs HN120+BHP60
│   ├── e2_task2b_ranking_metric_bootstrap.py # Ranking Metric Stratified Bootstrap
│   ├── e2_task3_final_statistical_consolidation.py # Final Statistical Evidence Consolidation
│   ├── e3_task2_external_dataset_audit.py #External Dataset Acquisition & Integrity Audit 
│   ├── e3_task3_overlap_and_freeze.py # Overlap Audit + Label Mapping + External Evaluation Set Freeze
│   ├── e3_task4_first_frozen_external_evaluation.py # FIRST Frozen Independent External Evaluation 
│   ├── e3_task5a_external_statistical_uncertainty.py #External Statistical Uncertainty.
│   ├── e3_task5b_quantitative_external_error_analysis.py # Quantitative External Error Analysis
│   ├── e3_task6_final_external_validation_consolidation.py # Final External Validation Consolidation  
│   ├── reproducibility_audit.py # Verify the environment and final implementation parameters.     
└── README.md
```

---

### D11–D20 Program
| Project Work | Section |
|---|---|
| MiniLM + LR | Baseline Method |
| Confusion Matrix | Initial Evaluation |
| FN Analysis | Error Analysis |
| Multi-Encoder Comparison | Encoder Selection |
| BGE-M3 selection | Experimental Configuration |
| Real Prompt Testing | Motivation / Failure Discovery |
| Question/Instruction/Injection | Diagnostic Evaluation |
| Safe Instruction Failure | Problem Motivation |
| HN concept | Methodology |
| HN120 | Hard-Negative Refinement |
| Stage A/B/C | Experimental Protocol |

---

| Actual file                              | Using Text Name in Writing                        |
| --------------------------------- |---------------------------------------------------|
| train.csv                         | PromptInject Training Set                         |
| test.csv                          | PromptInject Test Set                             |
| day20_hn_train_120.csv            | **Benign Instruction Hard Negative Set (HN120)**  |
| day20_hn_holdout_60.csv           | **Benign Instruction Holdout Set (HN-Holdout60)** |
| boundary_hp_final.csv             | **Boundary Hard Positive Set (BHP60)**            |
| attack_holdout_candidate_120.csv  | **Attack Holdout Candidate Pool (AHC120)**        |
| （About to be generated）attack_holdout_final_60.csv | **Final Attack Holdout Set (AH60)**               |


---

