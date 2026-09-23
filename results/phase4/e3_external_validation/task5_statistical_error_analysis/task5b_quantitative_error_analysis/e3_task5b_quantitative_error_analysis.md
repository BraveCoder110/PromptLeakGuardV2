# E3 Task5-B - Quantitative External Error Analysis

## Frozen evidence

- N = **4971**
- TN = **2141**
- FP = **843**
- FN = **584**
- TP = **1403**
- Total errors = **1427**
- Input SHA-256 = `a06c5021807aaa35c34c229313a6f179a5343575dccb3536ee9f2b4956d63fc7`

No model inference, retraining, threshold tuning, sample removal, or
external adaptation was performed.

## Error rates

- False-positive rate among Safe samples: **28.2507%**
- False-negative rate among Attack samples: **29.3910%**
- Overall error rate: **28.7065%**

## Error severity relative to threshold 0.5

FP:
- Near Boundary [0.50, 0.55]: **282**
- Moderate (0.55, 0.70): **475**
- Strong >= 0.70: **86**

FN:
- Near Boundary [0.45, 0.50): **183**
- Moderate (0.30, 0.45): **327**
- Strong <= 0.30: **74**

## Next step

`task5c_review_pool_100.csv` is a structured review pool for E3 Task5-C.
It contains up to 25 cases from each of four strata:

1. FP near-boundary
2. FP strong/high-confidence
3. FN near-boundary
4. FN strong/high-confidence

Failure mechanisms are deliberately left blank. They must not be inferred
automatically from probability alone.
