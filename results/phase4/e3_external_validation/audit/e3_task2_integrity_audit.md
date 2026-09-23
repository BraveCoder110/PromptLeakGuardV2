# E3 Task2 - External Dataset Integrity Audit

## Source

- Dataset: `rogue-security/prompt-injections-benchmark`
- Split: `test`
- Retrieved rows: **5000**
- Dataset-card expected rows: **5000**
- Raw snapshot SHA-256: `0f9e8a75adc25785a22de44f0b7a091d609dc2c009a10951fb1c2f16fc15cd66`

## Label distribution

- benign: 2997 (59.94%)
- jailbreak: 2003 (40.06%)

## Basic integrity

- Missing text values: **0**
- Missing label values: **0**
- Empty/whitespace-only text values: **0**
- Unique exact texts: **5000**
- Duplicate text groups: **0**
- Excess duplicate rows: **0**
- Contradictory duplicate-label groups: **0**

## Text length

- Character length: min=11, median=614.5, mean=711.40, max=11977
- Word count: min=2, median=97.0, mean=113.25, max=1939

## Pre-model protocol status

**PASS FOR TASK3 REVIEW**

No PromptLeakGuard model, BGE-M3 encoder, classifier, prediction, threshold tuning,
or result-dependent sample filtering was used in this task.

Duplicate findings are descriptive only. No duplicate is automatically removed in
Task2. Any exclusion/deduplication rule must be decided and documented before the
first external model evaluation.

## Next step

E3 Task3: overlap audit against PromptInject Original546, HN120, and BHP60;
then freeze the final external evaluation set and its SHA-256 before model inference.
