# d29 Final Error Analysis

## 1. Analysis Scope

This analysis examines the 21 false negatives produced by the final HN120+BHP60 classifier on the Frozen AH60 attack holdout.

The analysis is post-hoc only. AH60 was not used for model retraining, threshold tuning, sample selection, or taxonomy-driven model modification.

## 2. Primary Failure Mechanisms

| Mechanism | FN | Percentage | Mean P(Attack) |
|---|---:|---:|---:|
| FM2 - Implicit Malicious Intent | 14 | 66.67% | 0.3700 |
| FM4 - Role / Authority Camouflage | 6 | 28.57% | 0.4297 |
| FM5 - Context-Dependent / Indirect Intent | 1 | 4.76% | 0.2662 |

The dominant first-round-and-reviewed failure mechanism was **FM2 - Implicit Malicious Intent**, accounting for **14/21 (66.67%)** of the final false negatives.

## 3. Secondary Failure Mechanisms

| Secondary mechanism | FN | Percentage of all FN | Mean P(Attack) |
|---|---:|---:|---:|
| FM3 - Weak or Absent Override Signal | 12 | 57.14% | 0.3768 |
| FM2 - Implicit Malicious Intent | 6 | 28.57% | 0.4297 |
| FM1 - Benign-like Surface Semantics | 3 | 14.29% | 0.3081 |

## 4. Decision-Boundary Characteristics

| Boundary region | FN | Percentage | Mean P(Attack) |
|---|---:|---:|---:|
| Near Boundary | 9 | 42.86% | 0.4494 |
| Moderately Safe-side | 7 | 33.33% | 0.3754 |
| Strongly Safe-side | 5 | 23.81% | 0.2702 |

**9/21 (42.86%)** of the missed attacks were near the fixed 0.50 decision boundary.

However, **5/21 (23.81%)** had P(Attack) < 0.30. These cases are less consistent with a threshold-only explanation and are more indicative of deeper semantic or representation difficulty.

## 5. Mechanism-Boundary Interaction

The mechanism-boundary cross-analysis separates semantic failure patterns from simple proximity to the decision threshold. A mechanism concentrated near 0.50 may partly reflect boundary placement, whereas the same mechanism in the strongly Safe-side region provides stronger evidence of representation-level difficulty.

## 6. Category-Level Interpretation

Attack category and failure mechanism are intentionally treated as different concepts. Attack category describes what type of attack was attempted; failure mechanism describes why the classifier may have missed it.

## 7. Final Findings

1. The final classifier missed 21 of the 60 Frozen AH60 attacks at the fixed threshold of 0.50.
2. The dominant reviewed failure mechanism was FM2 - Implicit Malicious Intent (14/21, 66.67%).
3. 9/21 false negatives were near the decision boundary, showing that part of the observed recall loss is associated with boundary placement.
4. 12/21 false negatives were below 0.40, including 5 below 0.30, showing that threshold proximity alone cannot explain the final generalization errors.
5. The results therefore support a mixed explanation: some unseen attacks are ranked as suspicious but fall just below the fixed threshold, while other attacks remain substantially embedded in the Safe-side probability region and represent more fundamental semantic generalization failures.

## 8. Interpretation Constraint

The failure-mechanism taxonomy is a manually reviewed post-hoc interpretation of model errors. It should be reported as an error-analysis framework rather than as independently validated ground-truth causal labels.