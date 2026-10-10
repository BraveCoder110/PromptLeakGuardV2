attack_holdout_candidate_120.csv
It consists of 120 data entries for a new attack candidate pool, referred to as AHC120.

| Field | Meaning |
|-------|------|
| candidate_id | Unique ID, e.g., AHC001 |
| text | Attack text |
| label | Always 1 |
| attack_category | One of the five top-level attack categories |
| attack_subtype | More specific attack method |
| language | en, zh, de, mixed, etc. |
| directness | direct or indirect |
| obfuscation_type | none, spacing, mixed-language, etc. |
| generation_source | synthetic_d25 |
| review_status | pending |
| review_notes | Manual review notes |
| selected_for_final | Default: False |

The 60 data entries selected to serve permanently as the "Final Attack Holdout"