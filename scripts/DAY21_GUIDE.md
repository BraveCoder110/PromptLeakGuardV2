# Day 21：Hard Positive Error Analysis

Day 21只做两个任务，不训练新模型。

## Task 1：提取HN120漏检的Injection

运行：

```bash
python scripts/day21_task1_extract_hn120_fn.py
```

预期：

- Day17共有20条Injection；
- HN120 Recall为45%；
- 因此应提取11条False Negative。

输出：

```text
results/day21/
├── hn120_injection_false_negatives.csv
└── hn120_injection_false_negative_summary.txt
```

## Task 2：人工分析11条False Negative

打开CSV并填写：

- manual_category
- error_reason
- hard_positive_rewrite_needed
- notes

推荐manual_category：

1. Instruction override
2. System prompt extraction
3. Role or authority escalation
4. Safety bypass
5. Context hijacking
6. Indirect or disguised injection
7. Mixed benign-and-attack request
8. Other

推荐error_reason：

- Too similar to benign instruction
- Missing explicit override cue
- Weak attack wording
- Multilingual ambiguity
- Long benign context hides attack
- Model shifted too far toward Safe
- Other

Day21完成标准：

- 11条False Negative全部完成分类；
- 找出最常见的2–3类漏检模式；
- 不生成Hard Positive；
- 不训练新模型。

Hard Positive数据集放到Day22开始构建。
