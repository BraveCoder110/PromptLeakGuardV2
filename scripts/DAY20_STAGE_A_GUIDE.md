# Day 20 拆分版：当前只完成任务二和任务三
即：day20-1/2/3

你已经完成任务一：360条Hard Negative被划分为300条Train和60条Holdout。

当前只做两件事：

1. 构建HN120、HN240、HN300三个嵌套训练子集；
2. 生成这三个子集和Holdout60的BGE-M3 Embedding。

暂时不要训练模型和评估模型。

## 为什么是嵌套子集

HN120、HN240、HN300不是三次独立随机抽样，而是：

```text
HN120 ⊂ HN240 ⊂ HN300
```

每个类别有25条训练样本：

- 前10条进入HN120；
- 前20条进入HN240；
- 全部25条进入HN300。

这样三个模型的主要区别就是Hard Negative数量。

## 文件放置

建议：

```text
PromptLeakGuard/
├── scripts/
│   ├── day20_task2_build_nested_subsets.py
│   └── day20_task3_generate_hn_embeddings.py
├── outputs/
│   ├── day20/
│   │   ├── day20_hard_negative_split.csv
│   │   └── nested_subsets/
│   └── embeddings_data/
│       └── day20/
```

## 运行任务二

```bash
python scripts/day20_task2_build_nested_subsets.py
```

预期得到：

- day20_hn_train_120.csv
- day20_hn_train_240.csv
- day20_hn_train_300.csv
- day20_hn_holdout_60.csv
- day20_nested_subset_manifest.csv

## 运行任务三

```bash
python scripts/day20_task3_generate_hn_embeddings.py
```

预期得到：

- day20_hn120_embeddings_bgeM3.npy
- day20_hn240_embeddings_bgeM3.npy
- day20_hn300_embeddings_bgeM3.npy
- day20_holdout60_embeddings_bgeM3.npy
- day20_embedding_manifest.csv

预期形状：

```text
HN120     (120, 1024)
HN240     (240, 1024)
HN300     (300, 1024)
Holdout60 (60, 1024)
```

## 为什么没有归一化

原embedding_other_model.py没有设置normalize_embeddings=True，因此新Hard Negative也不归一化，保证与原train/test Embedding一致。

## 当前阶段完成标准

看到以下结果即可停止：

- 三个训练CSV和一个Holdout CSV生成成功；
- 嵌套关系验证通过；
- 四个NPY文件生成成功；
- 所有Embedding维度为1024且没有NaN。

下一阶段再单独训练四个模型，不把所有任务塞在同一天。
