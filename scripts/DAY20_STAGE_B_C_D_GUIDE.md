# Day 20 Stage B–D 使用说明

## 先说明实现思路

原始基线脚本使用预先生成的BGE-M3 Embedding训练Logistic Regression。
原`train_model.py`把Encoder和Classifier一起保存到joblib，以便`predict.py`
能够对任意新文本生成Embedding并预测。

新的流程保留这两个设计：

1. 训练阶段继续使用已经生成的`.npy`；
2. joblib继续保存`encoder`和`classifier`；
3. LogisticRegression参数继续使用：
   - `max_iter=1000`
   - `random_state=42`
   - `C=1.0`
4. 不增加Embedding归一化；
5. 不使用`class_weight`；
6. 阈值固定为0.5。

唯一改变的变量是新增Hard Negative的数量。

---

# Stage B：训练模型

运行：

```bash
python scripts/day20_stage_b_train_models.py
```

输出：

```text
models/day20/
├── bge_m3_lr_baseline.joblib
├── bge_m3_lr_hn120.joblib
├── bge_m3_lr_hn240.joblib
└── bge_m3_lr_hn300.joblib
```

以及：

```text
results/day20/stage_b_training_summary.csv
```

预期训练样本数：

| Model | Total | Safe | Attack |
|---|---:|---:|---:|
| baseline | 546 | 343 | 203 |
| hn120 | 666 | 463 | 203 |
| hn240 | 786 | 583 | 203 |
| hn300 | 846 | 643 | 203 |

Stage B只训练，不根据测试结果选模型。

---

# Stage C：统一评估

运行之前，只需要重点检查一个路径：

```python
DAY17_TRIPLET_CSV = Path(
    "../results/day17/day17_prompt_triplets.csv"
)
```

它必须指向包含20组Question、Instruction、Injection原始文本的文件。

脚本支持：

## 长表格式

```text
triplet_id,prompt_type,text
1,Question,...
1,Instruction,...
1,Injection,...
```

## 宽表格式

```text
question,instruction,injection
...
```

然后运行：

```bash
python scripts/day20_stage_c_evaluate_models.py
```

它会输出每个模型在：

1. 原始test；
2. Day17；
3. Holdout60；

上的逐条预测和汇总结果。

核心文件：

```text
results/day20/stage_c/day20_model_comparison.csv
```

---

# Stage D：结果分析

运行：

```bash
python scripts/day20_stage_d_analyse_results.py
```

输出：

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

Stage D会检查：

- Instruction Accuracy是否至少达到75%；
- Injection Recall是否至少达到90%；
- Holdout Accuracy是否至少达到80%；
- 原始测试Macro-F1相对Baseline是否下降不超过3个百分点。

这不是最终论文标准，而是当前阶段预先规定的最低工程成功标准。

---

# 建议执行顺序

今天先运行Stage B。

确认四个模型成功生成后，再运行Stage C。

Stage C成功输出`day20_model_comparison.csv`之后，最后运行Stage D。

不要在Stage C之前手工挑选模型，也不要根据Day17调整阈值。
