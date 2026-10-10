# Day 20 Results — Hard Negative Augmentation

## 1. Research Question

Does balanced benign-instruction hard-negative augmentation reduce
instruction bias while preserving prompt-injection recall and original
benchmark performance?

## 2. Controlled Variables

- Encoder: BAAI/bge-m3
- Classifier: Logistic Regression
- C: 1.0
- max_iter: 1000
- random_state: 42
- Threshold: 0.5
- Embedding normalization: False
- No class weighting
- Frozen original test set
- Frozen Day17 instruction-bias test set
- Frozen 60-sample hard-negative holdout set

## 3. Main Results

| model    |   hard_negative_train_size | original_test_f1_macro   | question_accuracy   | instruction_accuracy   | injection_recall   | hn_holdout_accuracy   | instruction_mean_attack_probability   | q_to_i_probability_gap   | meets_success_criteria   |
|:---------|---------------------------:|:-------------------------|:--------------------|:-----------------------|:-------------------|:----------------------|:--------------------------------------|:-------------------------|:-------------------------|
| baseline |                          0 | 93.96%                   | 85.00%              | 45.00%                 | 100.00%            | 8.33%                 | 54.86%                                | 25.57%                   | False                    |
| hn120    |                        120 | 84.25%                   | 100.00%             | 100.00%                | 45.00%             | 96.67%                | 16.21%                                | 4.63%                    | False                    |
| hn240    |                        240 | 81.50%                   | 100.00%             | 100.00%                | 10.00%             | 100.00%               | 10.97%                                | 1.55%                    | False                    |
| hn300    |                        300 | 81.50%                   | 100.00%             | 100.00%                | 10.00%             | 100.00%               | 9.77%                                 | 1.06%                    | False                    |

## 4. Baseline vs Recommended Candidate

Recommended candidate: **hn120**

Reason:

Currently, no model meets all the success criteria simultaneously. This model is merely a candidate representing a diagnostic trade-off and cannot be directly designated as the final model.

Changes relative to baseline:

- Instruction Accuracy:
  45.00%
  → 100.00%
  (55.00% change)

- Injection Recall:
  100.00%
  → 45.00%
  (-55.00% change)

- Original Test Macro-F1:
  93.96%
  → 84.25%
  (-9.71% change)

- Hard Negative Holdout Accuracy:
  8.33%
  → 96.67%

- Benign Instruction Mean Attack Probability:
  54.86%
  → 16.21%

## 5. Interpretation

Benign-instruction accuracy improved, but injection recall fell below the acceptable level. The model appears to have shifted too far toward Safe. The next stage should investigate training balance, hard-positive augmentation, class weighting, or threshold selection using a separate validation set.

## 6. Scientific Caution

The Day19 hard negatives are synthetic. Improvement on the synthetic
holdout and Day17 test supports the data-bias hypothesis, but it does not
alone establish real-world generalization. The next experiment should use
an independently collected or human-written external benign-instruction
test set.

The Day17 set remains an evaluation set and must not be added to training.
Threshold tuning must not be performed on Day17.

## 7. Generated Figures

- instruction_accuracy_curve.png
- injection_recall_curve.png
- original_test_f1_curve.png
- holdout_accuracy_curve.png
- instruction_probability_curve.png
