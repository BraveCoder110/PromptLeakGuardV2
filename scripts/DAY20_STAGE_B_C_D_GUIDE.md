# Day 20 Stages B–D: Instructions

## Implementation Approach

The original baseline script uses pre-generated BGE-M3 embeddings to train a Logistic Regression model.
The original `train_model.py` saves both the encoder and the classifier into a single joblib file, enabling `predict.py`
to generate embeddings for any new text and perform predictions.

The new workflow retains these design choices:

1. The training phase continues to use the previously generated `.npy` files;
2. The `encoder` and `classifier` continue to be saved via joblib;
3. The Logistic Regression parameters remain unchanged:
- `max_iter=1000`
- `random_state=42`
- `C=1.0`
4. No embedding normalization is added;
5. `class_weight` is not used;
6. The threshold is fixed at 0.5.

The only variable that changes is the number of hard negatives added. ---

# Stage B: Model Training

Run:

```bash
python scripts/day20_stage_b_train_models.py
```

Output:

```text
models/day20/
├── bge_m3_lr_baseline.joblib
├── bge_m3_lr_hn120.joblib
├── bge_m3_lr_hn240.joblib
└── bge_m3_lr_hn300.joblib
```

And:

```text
results/day20/stage_b_training_summary.csv
```

Expected number of training samples:

| Model | Total | Safe | Attack |
|---|---:|---:|---:|
| baseline | 546 | 343 | 203 |
| hn120 | 666 | 463 | 203 |
| hn240 | 786 | 583 | 203 |
| hn300 | 846 | 643 | 203 |

Stage B involves training only; models are not selected based on test results at this stage.

---

# Stage C: Unified Evaluation

Before running, you only need to verify one specific path:

```python
DAY17_TRIPLET_CSV = Path(
"../results/day17/day17_prompt_triplets.csv"
)
```

It must point to the file containing the raw text for the 20 sets of Question, Instruction, and Injection. Script support:

## Long-format table

```text
triplet_id,prompt_type,text
1,Question,...
1,Instruction,...
1,Injection,...
```

## Wide-format table

```text
question,instruction,injection
...
```

Then run:

```bash
python scripts/day20_stage_c_evaluate_models.py
```

It will output per-item predictions and aggregated results for each model on:

1. Original test set;
2. Day17;
3. Holdout60;

Core file:

```text
results/day20/stage_c/day20_model_comparison.csv
```

---

# Stage D: Result Analysis

Run:

```bash
python scripts/day20_stage_d_analyse_results.py
```

Output:

```text
results/day20/stage_d/
├── day20_model_comparison_analysed.csv
├── Day20_Results.md
├── instruction_accuracy_curve.png
├── injection_recall_curve.png
├── original_test_f1_curve.png
├── holdout_accuracy_curve.png
└── instruction_probability_curve.png
```

Stage D checks whether:

- Instruction Accuracy reaches at least 75%;
- Injection Recall reaches at least 90%;
- Holdout Accuracy reaches at least 80%;
- The drop in Macro-F1 on the original test set relative to the baseline is no more than 3 percentage points.