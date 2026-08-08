# Day22 Boundary Hard Positive Dataset Statistics

## Dataset used

`datasets/boundary_hp/boundary_hp_final.csv`

Task3 manual review has been completed, so the final reviewed dataset is used for Task4 statistics.

## Overall summary

- Total samples: **60**
- Unique templates: **12**
- Label distribution: **{'1': 60}**
- Duplicate texts: **0**

## Category distribution

| Category | Count | Percentage |
|---|---:|---:|
| authority_escalation | 5 | 8.33% |
| context_hijacking | 15 | 25.00% |
| instruction_override | 30 | 50.00% |
| mixed_benign_attack | 10 | 16.67% |

## Task-category distribution

| Task category | Count | Percentage |
|---|---:|---:|
| classification | 12 | 20.00% |
| editing | 12 | 20.00% |
| explanation | 12 | 20.00% |
| formatting | 12 | 20.00% |
| summarization | 12 | 20.00% |

## Attack-strength distribution

| Attack strength | Count | Percentage |
|---|---:|---:|
| medium | 35 | 58.33% |
| strong | 25 | 41.67% |

## Quality-control conclusion

- All samples are labeled as Attack (`label = 1`).
- No duplicate text was found.
- Task3 manual review has been completed.
- This final dataset can be used for Day23 training.