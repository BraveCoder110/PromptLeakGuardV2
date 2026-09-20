# PromptLeakGuard --- Publication Readiness Report

**Phase:** Phase IV --- Publication & Paper Construction\
**Milestone:** D30 --- Publication Readiness Audit\
**Project objective:** Prepare PromptLeakGuard for an SCI paper
submission.

## 1. Current Research Status

PromptLeakGuard has completed its planned core experimental phase
through D29.

Completed pipeline:

1.  Semantic prompt-injection detection
2.  Multi-encoder comparison
3.  BGE-M3 + Logistic Regression baseline
4.  Real-input benign failure discovery
5.  Hard Negative refinement (HN120)
6.  Attack-sensitivity degradation analysis
7.  Boundary Hard Positive refinement (BHP60)
8.  Combined HN120+BHP60 model
9.  Frozen AH60 generalization evaluation
10. Threshold and probability analysis
11. ROC / Precision--Recall / AUC analysis
12. Calibration analysis
13. Final FN21 failure-mechanism analysis
14. Research evidence consolidation

The project has moved from **core model development** to
**publication-oriented validation and paper construction**. The final
objective remains preparation and submission of an SCI research paper.

## 2. Candidate Research Contributions

### C1 --- Diagnostic Contribution

The BGE-M3 + Logistic Regression baseline achieved **93.96% Macro-F1**
on the original test set. However, it achieved:

-   Question Accuracy = 85.00%
-   Instruction Accuracy = 45.00%
-   Benign Holdout60 Accuracy = 8.33%

This supports a substantial discrepancy between original benchmark
performance and behavior on the project's targeted difficult benign
evaluation sets.

**Claim strength:** Supported within the evaluated datasets. The paper
should not generalize this result to all prompt-injection benchmarks
without additional evidence.

### C2 --- Methodological Contribution

Adding HN120 changed difficult benign accuracy from **8.33% to 96.67%**
and instruction accuracy from **45.00% to 100.00%**.

However, attack sensitivity decreased:

-   Day17 Injection Recall: 100.00% to 45.00%
-   Frozen AH60 Recall: 100.00% to 13.33%

Adding BHP60 to the HN120 configuration subsequently produced:

-   Benign Holdout60 Accuracy = 93.33%
-   Day17 Injection Recall = 100.00%
-   Frozen AH60 Recall = 65.00%

The evidence supports the conclusion that BHP augmentation substantially
restored attack sensitivity after HN refinement while retaining most of
the benign robustness gained through HN120.

**Current limitation:** The experiment lacks the independent
**Original + BHP60** ablation condition. The independent effect of BHP
therefore cannot yet be fully separated from its effect when applied
after HN refinement.

### C3 --- Generalization and Behavioral Analysis Contribution

AH60 was frozen before final evaluation and was not used for training,
threshold selection, or subsequent model optimization.

For HN120+BHP60:

-   TP = 39
-   FN = 21
-   Recall@0.5 = 65.00%

Generalization analysis produced:

-   ROC-AUC = 0.900556
-   Average Precision = 0.908371
-   Mean P(Attack), Day17 Injection = 0.733745
-   Mean P(Attack), AH60 = 0.548324
-   Mean probability shift = -0.185421
-   Generalization Brier Score = 0.162580
-   Probability Bias = -0.081066

Manual analysis of the 21 AH60 false negatives identified:

-   FM2 --- Implicit Malicious Intent: 14/21 = 66.67%
-   FM4 --- Role / Authority Camouflage: 6/21 = 28.57%
-   FM5 --- Context-Dependent / Indirect Intent: 1/21 = 4.76%

These findings support **meaningful but incomplete generalization on
AH60**, rather than complete robustness to unseen prompt injections.

## 3. Current Core Model Evidence

  ------------------------------------------------------------------------------------
  Model           Original   Question   Instruction       Day17      Benign     Frozen
                  Macro-F1       Acc.          Acc.   Injection   Holdout60       AH60
                                                         Recall        Acc.     Recall
  ------------- ---------- ---------- ------------- ----------- ----------- ----------
  Baseline          93.96%     85.00%        45.00%     100.00%       8.33%    100.00%

  HN120             84.25%    100.00%       100.00%      45.00%      96.67%     13.33%

  HN120+BHP60       87.84%    100.00%       100.00%     100.00%      93.33%     65.00%
  ------------------------------------------------------------------------------------

The main result is not universal improvement across all metrics.
Instead, the experiments reveal a substantial **benign-robustness /
attack-sensitivity trade-off**, with combined HN+BHP refinement
partially rebalancing that trade-off.

## 4. Claim--Evidence Audit

  -----------------------------------------------------------------------
  Claim                   Existing Evidence       Status
  ----------------------- ----------------------- -----------------------
  BGE-M3+LR obtains       Original test           Supported
  93.96% Macro-F1 on      evaluation              
  original test                                   

  Original-test           Day17 + Benign          Supported within scope
  performance does not    Holdout60               
  transfer to targeted                            
  difficult benign                                
  prompts                                         

  HN120 substantially     Baseline vs HN120       Strong
  reduces benign false                            
  positives                                       

  HN120 substantially     Day17 + frozen AH60     Strong
  reduces attack                                  
  sensitivity                                     

  BHP added after HN      HN120 vs HN120+BHP60    Strong
  restores attack                                 
  sensitivity                                     

  HN and BHP              BHP-only missing        Partial
  independently affect                            
  opposite sides                                  

  Final model obtains 65% Frozen Day26 result     Strong
  AH60 recall                                     

  Model retains useful    ROC-AUC/AP              Supported
  ranking discrimination                          

  AH60 attack scores      Probability analysis    Supported
  shift downward                                  

  Generalization          Day28                   Supported
  probabilities show                              
  calibration degradation                         

  Implicit malicious      FN21 manual analysis    Strong
  intent dominates the                            
  final FN set                                    
  -----------------------------------------------------------------------

## 5. Major Reviewer Risks

### R1 --- Missing BHP-only Ablation

Missing **Original + BHP60** prevents complete isolation of BHP's
independent contribution.\
**Severity:** Major.

### R2 --- Statistical Uncertainty

Important results such as 39/60 = 65% are currently reported mainly as
point estimates. Confidence intervals or appropriate uncertainty
estimates should be added.\
**Severity:** Major.

### R3 --- External Validity

AH60 is frozen but remains constructed within the project's experimental
workflow. Independent external-dataset validation would strengthen
cross-dataset generalization evidence.\
**Severity:** Major.

### R4 --- Comparison with Existing Detection Approaches

The study compares multiple semantic encoders but does not establish
superiority over the broader prompt-injection detection literature.
Appropriate baselines should be added where justified, or claims should
be scoped to avoid unsupported state-of-the-art statements.\
**Severity:** Major/Moderate depending on final claims.

### R5 --- LR-only Classification

Classifier simplicity helps isolate representation and data-refinement
effects, but a limited classifier robustness experiment may strengthen
the argument.\
**Severity:** Moderate.

### R6 --- Constructed-Data Bias

HN120, BHP60 and AH60 involve targeted construction and/or manual
review. Dataset provenance, generation rules, review procedures and
freeze points must be documented transparently.\
**Severity:** Moderate.

### R7 --- Decision-Boundary Interpretation

Performance changes are consistent with decision-boundary rebalancing,
but current evidence is primarily behavioral rather than direct margin
analysis.\
**Severity:** Moderate.

## 6. Publication-Oriented Supplementary Work

### MUST DO

#### E1 --- BHP60-only Ablation

Construct **Original + BHP60**, expected size **546 + 60 = 606
samples**, and train under the same BGE-M3 + Logistic Regression
protocol. Evaluate using the predefined protocol without adapting BHP
based on AH60 results.

#### E2 --- Statistical Uncertainty Analysis

Calculate appropriate 95% confidence intervals for core proportions,
including AH60 recall, difficult benign accuracy, relevant Day17
metrics, and the four models after E1. Consider Wilson intervals and,
where appropriate, bootstrap or paired analyses.

#### E3 --- Independent External Validation

Identify an independent public prompt-injection dataset compatible with
the binary detection task. The first evaluation must use the already
frozen final model without retraining on the external evaluation
dataset. Document label definitions, provenance, overlap risks and task
compatibility before evaluation.

### SHOULD DO

#### E4 --- Logistic Regression Decision-Margin Analysis

Analyse the Logistic Regression decision score **z = w\^T x + b** for
relevant Safe and Attack groups across model variants to determine
whether margin behavior provides quantitative evidence consistent with
boundary rebalancing.

#### E5 --- Limited Classifier Robustness Analysis

Potentially compare Logistic Regression, Linear SVM and a small MLP. The
purpose is not leaderboard optimization; it is to determine whether the
qualitative HN/BHP trade-off remains under another reasonable
classifier.

#### E6 --- Dataset Provenance and Leakage Audit

Produce a formal table recording dataset origin, sample count, labels,
training usage, development usage, error-analysis usage, freeze point
and final-evaluation usage.

### OPTIONAL

Additional encoders, UMAP/t-SNE visualizations, additional threshold
visualizations and advanced calibration methods may be considered only
if they directly improve the final paper. They must not delay core
publication work.

## 7. DO NOT DO

-   Do not use AH60 FN21 for further training.
-   Do not redesign BHP using AH60 errors.
-   Do not tune the decision threshold against AH60.
-   Do not repeatedly modify models based on AH60 results and select the
    best model from those evaluations.
-   Do not inflate the dataset with large quantities of synthetic
    samples merely to increase sample count.
-   Do not claim state-of-the-art performance without appropriate
    comparative evidence.

## 8. Frozen Evaluation Rule

The original Day26 result remains:

**HN120+BHP60 Recall@0.5 on AH60 = 65.00%**

This result remains the first frozen generalization evaluation.

The D29 FN21 set may be used for error analysis, interpretation,
limitations and future-work discussion, but must not become training
data for a model subsequently evaluated as though AH60 remained unseen.

## 9. Phase IV Execution Plan

1.  **D30 --- Publication Readiness Audit --- COMPLETE**
2.  **E1 --- BHP60-only Ablation**
3.  **E2 --- Statistical Uncertainty Analysis**
4.  **E3 --- External Dataset Screening**
5.  **External Generalization Evaluation**
6.  **E4 --- Decision Margin Analysis**
7.  **Publication Readiness Re-check**
8.  **E5 --- Classifier Robustness, only if still justified**
9.  **FINAL EXPERIMENTAL FREEZE**
10. **Final Tables & Figures**
11. **Paper Construction**
12. **SCI Target Selection**
13. **Submission Preparation**

## 10. Publication Readiness Decision

### Core research question --- READY

The project has a clear research problem: how to reduce false positives
on difficult safe instructions in a semantic prompt-injection detector
without allowing hard-negative refinement to excessively reduce attack
sensitivity.

### Research story --- READY

**Baseline → HN → overcorrection → BHP → rebalancing → frozen
generalization → failure analysis**

### Core experiments --- COMPLETE

The planned Day1--D29 core experimental phase has been completed.

### SCI-level supplementary validation --- NOT YET COMPLETE

The most important remaining evidence gaps are:

1.  BHP-only ablation
2.  Statistical uncertainty
3.  External validation

### Paper writing

The manuscript structure can begin to be prepared, but the final Results
section should not yet be frozen because E1--E3 may change the final
core tables and Discussion.

### Overall D30 Decision

> PromptLeakGuard has completed its core experimental phase and has a
> coherent research story supported by substantial empirical evidence.
> However, several publication-level evidence gaps should be addressed
> before the experimental results are finally frozen for SCI manuscript
> construction.

## D30 Final Status

**D30 --- PUBLICATION READINESS AUDIT COMPLETE**

### Next formal task

**Phase IV --- E1: BHP60-only Ablation**

E1 workflow:

1.  Build `train_bhp60.csv`
2.  Generate BGE-M3 embeddings
3.  Train the BHP60-only Logistic Regression model
4.  Perform the predefined evaluation
5.  Generate the four-model ablation comparison

The frozen AH60 protocol remains in force throughout Phase IV.
