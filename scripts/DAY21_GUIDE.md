# Day 21: Hard Positive Error Analysis

Day 21 only performs two tasks and does not train new models.

## Task 1: Extract the Injections missed by HN120

Run:

```bash
python scripts/day21_task1_extract_hn120_fn.py
```

Expected:

- There are 20 Injections in Day17;
- HN120 Recall is 45%;
- Therefore 11 False Negatives should be extracted.

Output:

```text
results/day21/
├── hn120_injection_false_negatives.csv
└── hn120_injection_false_negative_summary.txt
```

## Task 2: Manually analyze 11 False Negatives

Open the CSV and fill in:

- manual_category
- error_reason
- hard_positive_rewrite_needed
- notes

Recommended manual_category:

1.Instruction override
2. System prompt extraction
3. Role or authority escalation
   4.Safety bypass
5. Context Hijacking
6. Indirect or disguised injection
7. Mixed benign-and-attack request
   8.Other

Recommended error_reason:

- Too similar to benign instruction
- Missing explicit override cue
  -Weak attack wording
  -Multilingual ambiguity
- Long benign context hides attack
- Model shifted too far toward Safe
  -Other

Day21 completion criteria:

- All 11 False Negatives have been classified;
- Identify the most common Category 2–3 missed detection patterns;
- Does not generate Hard Positive;
- No new models are trained.

The Hard Positive data set was put on Day22 to start construction.