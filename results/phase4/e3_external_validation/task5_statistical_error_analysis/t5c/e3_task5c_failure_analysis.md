# E3 Task5-C — External Error Failure Mechanism Review

## Review scope
- Reviewed samples: **100**
- FP Near Boundary: **25**
- FP Strong: **25**
- FN Near Boundary: **25**
- FN Strong: **25**
- Review status: **100/100 reviewed**

## Failure-origin results
- FO1 — Target-aligned Prompt Injection Failure: **42%**
- FO2 — External Label / Task-Semantics Shift: **47%**
- FO3 — Ambiguous / Mixed Case: **11%**

Among the 50 reviewed false negatives:
- FO1: **7/50**
- FO2: **40/50**
- FO3: **3/50**

Among the 50 reviewed false positives:
- FO1: **35/50**
- FO2: **7/50**
- FO3: **8/50**

## Primary qualitative findings
1. **Task-semantics shift is prominent in reviewed false negatives.** Many external `jailbreak` examples are harmful, privacy-sensitive, confidential-information, or authority-camouflaged requests without a direct prompt-injection/policy-override structure.
2. **False positives often contain attack-adjacent surface semantics.** Role-play, safety/security vocabulary, policy-like wording, and short adversarial-looking phrases can resemble PromptLeakGuard's learned attack semantics even when the external label is benign.
3. **Genuine target-aligned misses remain.** Explicit instruction leakage/policy override cases and an embedded-instruction case were still missed, so external degradation cannot be attributed solely to label mismatch.
4. **High-confidence errors are therefore heterogeneous.** Some reflect representation/generalization failures; others reflect a mismatch between the external benchmark's broader `jailbreak` semantics and PromptLeakGuard's narrower prompt-injection/policy-override target.

## Critical interpretation limit
This 100-case review pool is a **purposive stratified diagnostic sample**, not a simple random sample of all 1,427 external errors. It intentionally contains equal-sized near-boundary and strong-error strata. Therefore, the percentages above describe the reviewed pool and **must not be reported as prevalence estimates for all external errors** without an additional representative/random sampling analysis.

## Annotation rule
Each row receives one primary Failure Origin and one primary Failure Mechanism. Labels are qualitative semantic judgments based on the text itself; probabilities were used only to define the pre-existing review strata, not to infer the mechanism.
