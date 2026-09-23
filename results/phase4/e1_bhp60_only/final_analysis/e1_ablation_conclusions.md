# E1 Final Four-Model Ablation Analysis

## 1. Purpose

E1 was designed to close the missing BHP60-only ablation gap identified during
the publication-readiness audit. No new threshold selection or post-hoc model
tuning was performed. The four frozen variants differ only in the composition
of the training augmentation:

| Model | HN120 | BHP60 | Training N |
|---|---:|---:|---:|
| Baseline | No | No | 546 |
| HN120 | Yes | No | 666 |
| BHP60-only | No | Yes | 606 |
| HN120+BHP60 | Yes | Yes | 726 |

## 2. Headline Results

| Model | Original Macro-F1 | Question Acc. | Instruction Acc. | Injection Recall | Benign H60 Acc. | AH60 Recall |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 93.96% | 85.00% | 45.00% | 100.00% | 8.33% | 100.00% |
| HN120 | 84.25% | 100.00% | 100.00% | 45.00% | 96.67% | 13.33% |
| BHP60-only | 94.83% | 70.00% | 30.00% | 100.00% | 5.00% | 100.00% |
| HN120+BHP60 | 87.84% | 100.00% | 100.00% | 100.00% | 93.33% | 65.00% |

## 3. HN120 Effect

Relative to the baseline, HN120 changes Benign Holdout60 accuracy from
8.33% to
96.67%
(+88.33 pp), while frozen AH60 attack recall changes from
100.00% to
13.33%
(-86.67 pp).

Within this evaluation setting, this provides strong behavioral evidence that
HN120 improves recognition of difficult benign instructions, but that this gain
is accompanied by a substantial reduction in attack sensitivity.

## 4. BHP60-Only Effect

Relative to the baseline, BHP60-only changes Benign Holdout60 accuracy from
8.33% to
5.00%
(-3.33 pp), while frozen AH60 recall remains
100.00% (+0.00 pp relative to baseline).

BHP60-only therefore does not provide evidence of improved hard-negative
robustness. Instead, its behavior is consistent with preserving strong
attack-side sensitivity: Day17 Injection recall is
100.00%, and AH60 recall is
100.00%.

The minimum AH60 attack probability for BHP60-only is
0.6048, which remains above the frozen
0.5 decision threshold.

## 5. Combined HN120+BHP60 Effect

The most informative conditional comparison is HN120+BHP60 versus HN120.
Adding BHP60 after HN120 increases frozen AH60 recall from
13.33% to
65.00%
(+51.67 pp), while Benign Holdout60 accuracy changes from
96.67% to
93.33%
(-3.33 pp).

Day17 Injection recall also changes from 45.00% for
HN120 to 100.00% for HN120+BHP60.

These results support a complementary-role interpretation: HN120 is associated
with strong hard-negative robustness, whereas BHP60 provides attack-side
counterbalancing when added to HN120. The combined model retains most of the
HN120 hard-negative gain while partially restoring attack sensitivity.

## 6. Important Limitation

The combined model does not eliminate the trade-off. Its frozen AH60 recall is
65.00%, below the 100.00%
observed for the baseline and the 100.00% observed for
BHP60-only. Therefore, the evidence supports *partial restoration*, not complete
resolution of the benign-robustness/attack-sensitivity trade-off.

The ablation results are behavioral evidence. They do not by themselves prove
a geometric movement of the classifier decision boundary. Any such mechanism
claim should be reserved for the later margin/decision-boundary analysis.

## 7. Publication-Level Takeaway

A concise paper-ready interpretation is:

> Hard-negative augmentation substantially improved robustness to difficult
> benign instructions but reduced sensitivity to unseen attacks. Boundary hard
> positives alone preserved high attack sensitivity without improving
> hard-negative robustness. When combined with hard negatives, boundary hard
> positives recovered a substantial portion of the lost attack recall while
> retaining most of the hard-negative robustness gain, supporting complementary
> roles for the two augmentation strategies.

## 8. E1 Status

E1 BHP60-only ablation: COMPLETE.

All headline values in this report were read from the frozen experiment CSV
artifacts and cross-validated before consolidation.
