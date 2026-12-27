# Corrected evaluation: results

Generated from `results.json`. Data file SHA-256: `233402a1472aea40ec5b605e38ee7f03c820985fdc1994d908f155ed5db64cb4`; 2999 labelled recipes. Environment: {'python': '3.12.3', 'scikit_learn': '1.9.1', 'numpy': '2.4.3', 'pandas': '3.0.1'}.

Protocol: stratified internal test set of 20% (600 recipes) held out; 5-fold stratified cross-validation on the remaining 2399 recipes provides the validation scores; models are refitted on those 2399 recipes and scored once on the internal test set. Seeds: [42, 43, 44, 45, 46]. Seed 42 is the primary run (the one with confidence intervals and the confusion matrix).

## Primary run (seed 42)

| Model | Train (CV folds) | Validation acc (5-fold) | Validation macro-F1 | Test acc [95% CI] | Test macro-F1 [95% CI] | Chosen params |
|---|---|---|---|---|---|---|
| majority class | 0.269 | 0.269 ± 0.000 | 0.071 | 0.268 [0.233, 0.305] | 0.071 [0.063, 0.078] | - |
| SVM, description only | 0.998 | 0.735 ± 0.018 | 0.721 | 0.760 [0.725, 0.792] | 0.752 [0.714, 0.785] | {'C': 1.0} |
| SVM, all fields (baseline) | 1.000 | 0.920 ± 0.012 | 0.913 | 0.938 [0.918, 0.957] | 0.935 [0.912, 0.955] | {'C': 1.0} |
| SVM, all fields + numeric | 1.000 | 0.922 ± 0.014 | 0.915 | 0.928 [0.908, 0.948] | 0.924 [0.902, 0.945] | {'C': 10.0} |
| logistic regression, all fields | 1.000 | 0.908 ± 0.015 | 0.900 | 0.925 [0.903, 0.945] | 0.921 [0.898, 0.942] | {'C': 10.0} |
| centroid sims + logreg | 0.968 | 0.895 ± 0.020 | 0.885 | 0.893 [0.868, 0.918] | 0.887 [0.862, 0.912] | {'C': 1.0} |
| centroid sims + decision tree | 0.872 | 0.694 ± 0.025 | 0.677 | 0.702 [0.663, 0.738] | 0.688 [0.648, 0.723] | {'max_depth': 16} |
| centroid sims + random forest | 0.970 | 0.832 ± 0.009 | 0.821 | 0.823 [0.792, 0.852] | 0.813 [0.779, 0.843] | - |
| centroid sims + gradient boosting | 0.997 | 0.895 ± 0.008 | 0.888 | 0.887 [0.860, 0.913] | 0.884 [0.856, 0.909] | - |

Model with the highest mean validation accuracy (declared before looking at the test scores): **SVM, all fields + numeric**.

## Stability over 5 outer splits (seeds [42, 43, 44, 45, 46])

Mean and standard deviation over the outer splits. The splits overlap, so the standard deviations understate the real uncertainty.

| Model | Validation acc | Test acc | Test macro-F1 |
|---|---|---|---|
| majority class | 0.269 ± 0.000 | 0.268 ± 0.000 | 0.071 ± 0.000 |
| SVM, description only | 0.737 ± 0.008 | 0.749 ± 0.006 | 0.739 ± 0.007 |
| SVM, all fields (baseline) | 0.919 ± 0.005 | 0.931 ± 0.016 | 0.924 ± 0.018 |
| SVM, all fields + numeric | 0.920 ± 0.004 | 0.926 ± 0.017 | 0.919 ± 0.019 |
| logistic regression, all fields | 0.909 ± 0.002 | 0.922 ± 0.013 | 0.915 ± 0.016 |
| centroid sims + logreg | 0.895 ± 0.002 | 0.893 ± 0.014 | 0.885 ± 0.015 |
| centroid sims + decision tree | 0.691 ± 0.005 | 0.701 ± 0.025 | 0.686 ± 0.026 |
| centroid sims + random forest | 0.833 ± 0.006 | 0.833 ± 0.021 | 0.824 ± 0.022 |
| centroid sims + gradient boosting | 0.894 ± 0.003 | 0.893 ± 0.012 | 0.888 ± 0.012 |

Best model by validation accuracy in each run: seed 42: SVM, all fields + numeric, seed 43: SVM, all fields + numeric, seed 44: SVM, all fields (baseline), seed 45: SVM, all fields (baseline), seed 46: SVM, all fields + numeric.

## Negative control: shuffled labels

With the labels randomly permuted there is nothing to learn, so an honest protocol must score near chance (1/6 = 0.167 for six classes; the majority-class rate is 0.269).

| Protocol | Validation accuracy on shuffled labels |
|---|---|
| Corrected pipeline, SVM all fields | 0.188 |
| Corrected pipeline, centroid similarities + gradient boosting | 0.214 |
| Original protocol (centroids fitted on all rows), gradient boosting | 0.778 |

