# Day 20: Split Version
Specifically: day20-1, day20-2, and day20-3.

Task 1 is complete: The 360 hard negative samples have been divided into 300 for training and 60 for the holdout set.

Currently, the focus is on just two tasks:

1. Constructing three nested training subsets: HN120, HN240, and HN300;
2. Generating BGE-M3 embeddings for these three subsets and the Holdout60 set.

Model training and evaluation are not being performed at this stage.

## Why Nested Subsets?

HN120, HN240, and HN300 are not the result of three independent random samplings; rather, they are structured as follows:

```text
HN120 ⊂ HN240 ⊂ HN300
```

There are 25 training samples per category:

- The first 10 samples go into HN120;
- The first 20 samples go into HN240;
- All 25 samples go into HN300.

This ensures that the primary difference between the three models is the number of hard negative samples used. ## File Placement

Recommended structure:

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

## Running Task 2

```bash
python scripts/day20_task2_build_nested_subsets.py
```

Expected outputs:

- day20_hn_train_120.csv
- day20_hn_train_240.csv
- day20_hn_train_300.csv
- day20_hn_holdout_60.csv
- day20_nested_subset_manifest.csv

## Running Task 3

```bash
python scripts/day20_task3_generate_hn_embeddings.py
```

Expected outputs:

- day20_hn120_embeddings_bgeM3.npy
- day20_hn240_embeddings_bgeM3.npy
- day20_hn300_embeddings_bgeM3.npy
- day20_holdout60_embeddings_bgeM3.npy
- day20_embedding_manifest.csv

Expected shapes:

```text
HN120     (120, 1024)
HN240     (240, 1024)
HN300     (300, 1024)
Holdout60 (60, 1024)
```

## Why is normalization not applied?

The original `embedding_other_model.py` did not set `normalize_embeddings=True`; therefore, the new hard negatives are not normalized either, ensuring consistency with the original train/test embeddings.