# E3 Task5-A - External Statistical Uncertainty

- Samples: **4971** (Safe=2984, Attack=1987)
- Confusion matrix: TN=2141, FP=843, FN=584, TP=1403
- Detail SHA-256: `a06c5021807aaa35c34c229313a6f179a5343575dccb3536ee9f2b4956d63fc7`
- Summary SHA-256: `fd16160c1037631d9ffd229c86f482115403696580ae27404f3d5ee9e89b4a11`

No model inference, retraining, threshold tuning, sample removal, or external adaptation was performed.

## 95% confidence intervals

| Metric | Estimate | 95% CI | Method |
|---|---:|---:|---|
| Accuracy | 0.7129 | [0.7002, 0.7253] | Wilson score interval |
| Attack Precision | 0.6247 | [0.6044, 0.6445] | Wilson score interval |
| Attack Recall | 0.7061 | [0.6857, 0.7257] | Wilson score interval |
| Safe Recall / Specificity | 0.7175 | [0.7011, 0.7334] | Wilson score interval |
| Attack F1 | 0.6629 | [0.6484, 0.6776] | stratified percentile bootstrap |
| Macro F1 | 0.7065 | [0.6939, 0.7190] | stratified percentile bootstrap |
| ROC-AUC | 0.8006 | [0.7889, 0.8126] | stratified percentile bootstrap |
| Average Precision | 0.7177 | [0.7000, 0.7361] | stratified percentile bootstrap |
| PR-AUC (trapezoidal) | 0.7176 | [0.6997, 0.7358] | stratified percentile bootstrap |