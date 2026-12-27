# NLP Recipe Classification: Who Wrote This Recipe?

Multi-class text classification that predicts which of six chefs created a recipe from its text fields (name, description, tags, ingredients, steps) and a few numeric fields. The repository has three clearly separated layers: the **original academic implementation** (notebooks, preserved), a **methodological audit** of that work, and a **corrected evaluation pipeline** (new code) that compares models without data leakage and reports train, validation and internal-test results.

> **About this repository.** This is a cleaned snapshot of a group project for the *Natural Language* course (2025/26, MEIC, Instituto Superior Técnico), developed collaboratively by three students (see [AUTHORS.md](AUTHORS.md)); all three authors agreed to its publication. The Git history of the original repository is not included. **The course data is not included** (see [data/README.md](data/README.md)), so the notebooks and the experiments cannot be run without it. No licence has been chosen yet (see [Licence](#licence)).
>
> **Read this first.** The headline number of the original project, 94.5% accuracy, is a *validation* accuracy with leaky features and hyperparameters chosen on the same split; there was no labelled test set. The corrected pipeline reaches about **93% on a held-out internal test set** with a plain linear SVM, and the project's engineered feature approach, once its leakage is removed, reaches about 89%.

## Overview

- **Task.** Given a recipe, predict its creator among 6 chefs (ids 1533, 3288, 4470, 5060, 6357, 8688). Metric of the course: accuracy; macro-F1 is added in the corrected evaluation.
- **Data (not included).** 2,999 labelled recipes and an unlabelled test file of roughly 820 recipes. The classes are imbalanced: chef 4470 has 806 recipes (26.9%) and chef 6357 has 372 (12.4%), so a majority-class guess scores about 27%.
- **Layers of this repository.**

| Layer | Where | Status |
|---|---|---|
| Original Academic Implementation | `notebooks/` (14 notebooks) | Preserved. Code unchanged; clarification cells were added to six notebooks and one mislabelled accuracy was corrected (see [AUTHORS.md](AUTHORS.md)) |
| Methodological Audit | `scripts/leakage_check.py`, this README | Added in the portfolio preparation |
| Corrected Evaluation Pipeline | `recipe_pipeline/`, `tests/test_recipe_pipeline.py`, `results/corrected/` | **Added in the methodological revision**; not part of the course submission |

---

## Original Academic Implementation

Everything in this part describes the course submission as it was. The notebooks are in `notebooks/` (code only, outputs were not stored in the repository).

### NLP Pipeline

```mermaid
flowchart TD
    A["train.csv: name, date, tags, steps, description, ingredients"] --> B["Per-field analysis (notebooks 01-03)"]
    B --> C["Text normalisation: lowercase, whitespace, parse list fields, deduplicate tags and ingredients"]
    C --> D["TF-IDF per field (word n-grams) and one centroid per chef"]
    C --> E["Numeric features: steps, description length, '&' flag, date, number of ingredients"]
    C --> F["Sentence embeddings of name and description, fine-tuned per chef"]
    D --> G["Cosine similarity of each recipe to each chef centroid"]
    F --> H["Cosine similarity to chef embedding centroids"]
    G --> I["Processed feature table (notebook 04)"]
    E --> I
    H --> I
    I --> J["Trees, random forest, XGBoost, feed-forward network (notebook 05)"]
    J --> K["Best model and error analysis (notebook 06)"]
    I --> L["Same processing on the unlabelled test file (07) and predictions (08)"]
```

1. **Feature analysis** (notebook 01). Distributions per chef for the number of ingredients, steps and dates, and the most distinctive tokens. One finding was that the symbol `&` appears much more often in the recipes of chef 4470.
2. **TF-IDF** (notebooks 02). For each text field, a TF-IDF vectorizer (word n-grams, with and without stop-word removal) and one normalised centroid per chef; a recipe is classified by its nearest centroid, or described by its similarities to all centroids. Steps use bigrams. The best settings in the logged TF-IDF searches used no stop-word removal.
3. **Embeddings** (notebook 03). Four sentence-embedding models were compared with and without fine-tuning; see [Models and Fine-Tuning](#models-and-fine-tuning).
4. **Sentiment** (notebook 03). VADER sentiment scores of the description fed to a random forest. A negative result, kept for completeness.
5. **Processed dataset** (notebook 04). Parsed lists, numeric features (`n_steps`, description word count, `has_&`, date as year and month, `n_ingredients`) and the similarity features. **In the final notebooks the embedding similarity columns are random noise** (see the limitations).
6. **Models** (notebooks 05 and 06), **test-file processing** (07) and **prediction** (08).

### Models and Fine-Tuning

**Embedding models and fine-tuning (notebook 03).** `all-MiniLM-L6-v2`, `paraphrase-multilingual-mpnet-base-v2`, `distiluse-base-multilingual-cased-v2` and `intfloat/multilingual-e5-base` were used as frozen encoders (a recipe is assigned to the chef whose mean embedding is closest), and the two most promising ones were fine-tuned separately for the name and for the description. Fine-tuning builds positive pairs (two recipes of the same chef) and negative pairs (recipes of different chefs) and trains with a cosine-similarity loss, and later with `MultipleNegativesRankingLoss`. The grid covered `sample_size` (pairs per chef, 25 to 600 in the logged table), epochs (1 to 3) and `freeze`. In the code the `freeze` argument is never used: all but the last encoder layer are always frozen, so the `freeze=True` and `freeze=False` runs differ only by random pair sampling.

**Tree models (notebook 05).** A decision tree and a random forest swept over `max_depth` and `min_samples_split` with 5-fold cross-validation, and XGBoost swept over `max_depth`, `min_child_weight`, `subsample` and `colsample_bytree`. The final model used `max_depth=4, min_child_weight=1, gamma=0, subsample=0.8, colsample_bytree=0.7, learning_rate=0.05, n_estimators=400`.

**Neural networks (notebook 05).** Feed-forward networks (hidden layers (128, 64), (256, 128) or (512, 256), batch normalisation, dropout 0.3 to 0.4, L2 1e-4) over Keras `TextVectorization` TF-IDF bigram features of each text column plus scaled numeric features, with early stopping on validation accuracy. One experiment used only the original columns, another used the processed table.

### Experimental Results (original, validation only)

"Train" is accuracy on the rows the model was fitted on, "Validation" is accuracy on the held-out 20% (600 recipes) unless stated. Rows are **not** all measured with the same protocol and should not be ranked as a leaderboard.

| Approach | Train | Validation | Notes |
|---|---|---|---|
| VADER sentiment of the description + random forest | n/a | 0.285 | Close to the 27% majority-class rate |
| TF-IDF centroids, recipe name only | 0.90 | 0.392 | Best n-gram setting (1 to 3), no stop-word removal |
| Embedding centroids, name only, no fine-tuning | 0.418 | 0.373 | `multilingual-e5-base`, the best of four models |
| Embedding centroids, description only, no fine-tuning | 0.630 | 0.602 | `multilingual-e5-base` |
| Embedding centroids, name + description, no fine-tuning | 0.659 | 0.608 | `multilingual-e5-base`; the other three models: 0.490 to 0.550 |
| Embedding centroids, name + description, fine-tuned | 0.673 | 0.648 | Best of several dozen configurations, chosen on this split |
| TF-IDF centroids, tags and ingredients | 0.75 to 0.83 | 0.727 to 0.738 | Range over the logged configurations |
| TF-IDF centroids, description only | 0.864 | 0.698 | Best n-gram setting (1 to 2) |
| Feed-forward network, original text columns only | 1.000 | 0.900 / 0.900 / 0.893 | Three sizes; early stopping on this split |
| Feed-forward network, processed table (leaky features) | 1.000 | 0.882 | Stratified split; see the leakage section |
| Decision tree, processed table | 0.947 | 0.693 | 5-fold CV, best of the grid; earlier logged run |
| Random forest, processed table | 0.953 | 0.804 | 5-fold CV, best of the grid; earlier logged run |
| **XGBoost, processed table (final model)** | **1.000** | **0.945** | One random 80/20 split, hyperparameters chosen on it; leaky features |

For the final XGBoost model the logged per-class report on the 600 validation recipes shows precision between 0.86 and 0.99 and recall between 0.83 and 0.98 per chef (macro F1 0.94). The weakest class is chef 1533 (recall 0.83), whose recipes are most often confused with chef 3288.

![Validation confusion matrix of the final XGBoost model](docs/images/xgboost-confusion-matrix-validation.png)

![Embedding fine-tuning, validation accuracy](docs/images/embedding-finetuning-validation.png)

Fine-tuning improved the validation accuracy of the embedding classifier by about 2 to 4 points over the frozen model (0.608). The differences between fine-tuning configurations are 1 to 2 points, which is within the noise of a 600-recipe validation set (a standard error of about 2 points).


---

## Methodological Audit

A review of the original evaluation, done after the course, found the following.

1. **No test set.** The provided test file is unlabelled. The reported 94.5% was measured on a 20% split of the labelled file (600 recipes) that was also used to choose hyperparameters. The header of notebook 06 called the training accuracy "Test Accuracy" (corrected in this version).
2. **Label leakage in the TF-IDF similarity features.** In notebook 04 the vectorizers and chef centroids are fitted on all labelled recipes, and each recipe is then compared with centroids that contain itself. Any later split of that table leaks labels into the validation features. At test time (notebook 07) the centroids come from the training set only, so the model is trained on features that are more informative than the ones it receives. The deep-learning notebook has a flag named `INCLUDE_LEAKY_FEATURES`, which suggests the problem was noticed during the project.
3. **Random embedding features.** In notebooks 04 and 07 the embedding vectors are overwritten with `np.random.randn(...)` right after being computed. The 12 `embeddings_sim_*` columns of the processed table are noise (per-chef means about 0, and a nearest-chef rule on them reaches 16% to 17% accuracy, at chance level). The fine-tuned embeddings did not contribute to the final XGBoost model, although the group's report describes them as part of the approach.
4. **Other issues.** The summary bar chart in the tree-model notebook uses hard-coded accuracies (including a random forest at 45%) that do not match the logged results (a cross-validated random forest at 0.80); the first random forest cell reuses a `model` variable left from the decision-tree loop; the `freeze` option of the fine-tuning function has no effect; and the decision-tree and random-forest rows of the original results come from an earlier logged run.

### Quantifying the leakage

The original dataset is needed to rerun these checks (`python scripts/leakage_check.py data/raw/train.csv`). They use scikit-learn's gradient boosting as a stand-in for XGBoost (XGBoost was not available in the environment), so the numbers are **not** the original model's. Same features (without the random embedding columns), same 80/20 split:

| Protocol | Train | Validation |
|---|---|---|
| P1: features use all labelled rows, then split (as submitted) | 1.000 | 0.942 |
| P2: training features as submitted, validation features from training-only centroids (what happens at test time) | 1.000 | 0.882 |
| P3: leakage-free, training features computed out-of-fold | 1.000 | 0.908 |
| Reference: linear SVM on TF-IDF of the four text fields, fitted on training rows only | n/a | 0.910 |

![Leakage protocols](docs/images/leakage-protocols.png)


P1 reproduces the original 94.5% closely (94.2%), which supports the diagnosis that the leakage explains the inflation: when the features are computed without seeing the validation labels, the accuracy falls by 3 to 6 points. A plain linear model on TF-IDF reaches the same level as the leakage-free boosted model, so the engineered similarity features add little beyond what the text already provides. These are single runs on one split. The linear SVM of the corrected pipeline below scores higher than this reference (about 0.92 on validation) because it also uses the recipe name, a cleaner tokenizer and a tuned `C`.

The negative control below gives a stronger demonstration: with the labels randomly shuffled, the original protocol still "predicts" them with **0.78** validation accuracy, while the corrected pipeline stays near chance (details in the next part).

---

## Corrected Evaluation Pipeline

**Added in the methodological revision (new code, not part of the course submission).** Code in `recipe_pipeline/`, tests in `tests/test_recipe_pipeline.py`, outputs in `results/corrected/`.

### Protocol

```mermaid
flowchart TD
    A["Labelled recipes (2,999)"] --> B["Stratified split, seed s: internal test set 20% (600) | development set 80% (2,399)"]
    B --> C["Development set: stratified 5-fold cross-validation"]
    C --> D["Per fold: all vectorizers, centroids and scalers are fitted on the training part only"]
    D --> E["Validation score of the fold-validation part"]
    E --> F["Hyperparameters and best model chosen by mean validation accuracy"]
    F --> G["Refit on the whole development set"]
    G --> H["One evaluation on the internal test set: accuracy, macro-F1, confusion matrix, bootstrap 95% CI"]
```

- **Three disjoint roles.** *Training*: the rows a model is fitted on (in each CV fold, or the whole development set for the final refit). *Validation*: the held-out fold of the cross-validation, used for model and hyperparameter selection. *Internal test*: 20% of the labelled data (600 recipes), stratified, never used for any decision. With 2,999 labelled recipes this three-way split is feasible, although small (a 95% interval of about plus or minus 2 points).
- **No leakage by construction.** Every step that learns from data (TF-IDF vocabularies, chef centroids, standard scaling, classifiers) is inside a scikit-learn `Pipeline`, so it is refitted on the training part of each split. The chef-centroid similarity features are the corrected version of the original idea: `ChefCentroidSimilarity` computes the features of training rows **out-of-fold** (cross-fitting), so a training recipe is never compared with a centroid that contains it, and test rows are scored against centroids fitted on the training rows only. Nothing in the preparation step (`data.py`) uses labels.
- **Random embeddings removed.** The corrected pipeline has no embedding features. Real sentence embeddings need packages and model downloads that were not available for this revision, and the earlier embedding experiments (0.65 validation accuracy at best) were far below the TF-IDF models, so they were left out rather than approximated.
- **Models compared.** Majority class; the two course baselines (linear SVM on TF-IDF of the description only, and of all text fields); linear SVM with scaled numeric features added; logistic regression on TF-IDF; and the corrected versions of the original engineered approach: cross-fitted centroid similarities plus the numeric features, fed to logistic regression, a decision tree, a random forest and gradient boosting. XGBoost and TensorFlow were not available in this environment, so the boosted model is scikit-learn's `HistGradientBoostingClassifier` with the same depth (4), learning rate (0.05) and iterations (400) as the original XGBoost model, and the original feed-forward network is not re-evaluated.
- **Hyperparameters.** `C` in {0.1, 0.3, 1, 3, 10} for the SVMs and logistic regressions and `max_depth` in {4, 8, 16} for the decision tree, chosen by mean validation accuracy. The other models use fixed settings. (The validation scores of the chosen setting are slightly optimistic because they were also used for selection, which is why the untouched internal test set is reported.)
- **Fixed seeds and documentation.** The outer split, the CV folds, the cross-fitting folds and every model use fixed seeds. The primary run is seed 42; four further outer splits (43 to 46) measure stability. The results file records the Python, scikit-learn, NumPy and pandas versions and the SHA-256 of the data file. An independent second run of the primary seed produced identical results.
- **Disclosure.** A development smoke test printed the internal-test accuracy of three models once (seed 42) before the full run. The model list, grids and protocol were fixed beforehand, and no change was made afterwards.

### Results

Primary run (seed 42; full tables, including all seeds, in [results/corrected/results.md](results/corrected/results.md)). "Train" is the accuracy on the rows each CV fold was fitted on.

| Model | Train | Validation acc | Validation macro-F1 | Test acc [95% CI] | Test macro-F1 |
|---|---|---|---|---|---|
| majority class | 0.269 | 0.269 ± 0.000 | 0.071 | 0.268 [0.233, 0.305] | 0.071 |
| SVM, description only (course weak baseline) | 0.998 | 0.735 ± 0.018 | 0.721 | 0.760 [0.725, 0.792] | 0.752 |
| SVM, all fields (course strong baseline) | 1.000 | 0.920 ± 0.012 | 0.913 | 0.938 [0.918, 0.957] | 0.935 |
| SVM, all fields + numeric | 1.000 | 0.922 ± 0.014 | 0.915 | 0.928 [0.908, 0.948] | 0.924 |
| logistic regression, all fields | 1.000 | 0.908 ± 0.015 | 0.900 | 0.925 [0.903, 0.945] | 0.921 |
| centroid similarities + logistic regression | 0.968 | 0.895 ± 0.020 | 0.885 | 0.893 [0.868, 0.918] | 0.887 |
| centroid similarities + decision tree | 0.872 | 0.694 ± 0.025 | 0.677 | 0.702 [0.663, 0.738] | 0.688 |
| centroid similarities + random forest | 0.970 | 0.832 ± 0.009 | 0.821 | 0.823 [0.792, 0.852] | 0.813 |
| centroid similarities + gradient boosting (corrected original approach) | 0.997 | 0.895 ± 0.008 | 0.888 | 0.887 [0.860, 0.913] | 0.884 |

![Corrected model comparison](docs/images/corrected-model-comparison.png)

![Confusion matrix on the internal test set](docs/images/corrected-confusion-matrix-test.png)

Over five outer splits (seeds 42 to 46), the mean internal-test accuracy was 0.931 for the plain all-fields SVM, 0.926 for the SVM with numeric features, 0.893 for centroid similarities with gradient boosting and 0.268 for the majority-class guess. The best model by validation accuracy was the SVM with numeric features in three splits and the plain all-fields SVM in two; their test accuracies are statistically indistinguishable (in the three splits where the numeric variant was selected, the paired bootstrap interval of its accuracy difference with the plain SVM includes 0).

**Negative control (shuffled labels).** With the labels randomly permuted in the development set, validation accuracy was 0.19 for the corrected SVM and 0.21 for the corrected centroid-similarity gradient boosting (chance for six classes is 0.167), but 0.78 for the original protocol (centroids fitted on all rows, then cross-validated). The last number comes purely from leakage.

![Negative control](docs/images/negative-control-shuffled-labels.png)

### Interpretation

- A **plain linear SVM on TF-IDF of all text fields** is the strongest model here (about 93% on the internal test set), and the course's strong baseline is, in this evaluation, essentially as good as any model tried.
- The project's **engineered approach, with leakage removed, reaches about 89%** (gradient boosting and logistic regression on cross-fitted centroid similarities), roughly 4 points below the plain SVM, so the engineered features did not add value beyond the text itself. The original 94.5% overstated that approach by about 5 points.
- The description alone gives about 75%; the other fields (tags, ingredients, steps, name) account for most of the remaining accuracy.
- Training accuracy is 1.00 for the text models, so the gap between training and validation or test is large for all of them; accuracy is still high because the chefs' recipes are strongly distinguishable by vocabulary.
- Macro-F1 is close to accuracy for the strong models (0.92 for the baseline SVM), so the minority chefs are not neglected. The weakest class is chef 1533, most often confused with 3288 and 8688.

### Reproducing

```bash
python -m recipe_pipeline.run_experiment --train-csv data/raw/train.csv --out results/corrected   # roughly 40 minutes on a laptop CPU
python -m recipe_pipeline.report results/corrected/results.json                                  # tables and figures
python -m unittest discover -s tests -v                                                          # synthetic-data tests
```

The experiment reads the course file from the given path and writes only aggregate metrics (no recipe text, no per-recipe predictions). `--skip-controls` skips the negative controls and `--seeds` selects the outer splits.

---

## Evaluation and Limitations

**Train, validation and test.** In the original work only training and validation accuracy exist, and no test accuracy: the provided test file is unlabelled and the score that the course's automatic evaluation gave to the submitted predictions is not recorded here. In the corrected pipeline all three exist: training (in-fold fit), validation (cross-validation folds, used for selection) and a 600-recipe internal test set, which is not the course's test file.

**Limits of the corrected evaluation.**
- 600 test recipes give a confidence interval of about plus or minus 2 points, so differences smaller than that (for example between the two best SVMs) are not meaningful.
- The five outer splits overlap, so their spread understates the true variability. Results come from one dataset with one labelling and probably some label noise.
- Models were limited to scikit-learn: no XGBoost, no neural network and no embeddings were re-evaluated.
- The internal test set was used to score all nine models; the best model was chosen on validation only, but reporting nine test scores is itself a mild form of multiple comparison.
- Boosting and trees used fixed or lightly tuned hyperparameters, whereas the SVMs were tuned over `C`; a larger search might narrow the gap, although the original grids already explored the boosted models.
- The performance on the course's own test file cannot be assessed here.

**Limits of the original implementation.** See the audit above. In addition: single splits, no repeated seeds and no confidence intervals in the original work; the original data is not distributed, the notebooks depend on it and on locally fine-tuned checkpoints that are not included, no environment was pinned, and the notebooks were run on different Python versions (3.12 and 3.13).

## Getting Started

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt        # unpinned; a clean install was not tested
```

1. Put the course files in `data/raw/` (see [data/README.md](data/README.md)).
2. *Corrected pipeline* (needs only pandas, NumPy, SciPy, scikit-learn and Matplotlib): the commands under [Reproducing](#reproducing).
3. *Original notebooks*: run from the `notebooks/` directory in order, `01` to `03` (analysis and embeddings), `04` (processed training table), `05` (models), `06` (best model), `07` (processed test table), `08` (predictions). The embedding steps expect fine-tuned models saved locally by notebook 03.
4. *Audit script*: `python scripts/leakage_check.py data/raw/train.csv`. Figures of the original and audit parts: `python scripts/make_figures.py`.

### Checks run on this repository

- All notebook code cells parse, and all 14 notebooks are valid JSON. The notebooks were **not** re-executed (they need data and models that are not included).
- The tests in `tests/` pass. They run on an invented dataset and check, among other things, that training features are cross-fitted, that splits are disjoint and deterministic, that a shuffled-label control stays near chance for the corrected pipeline but not for the original protocol, and that every model fits and predicts.
- The corrected experiment (5 outer splits, 9 models, negative controls) was run on the original training file, read from its original location and not copied into this repository. The primary seed was run twice with identical results.

## Authors

Eduardo Cardoso, Martim Rito and Tiago Santos. Contributions to the original work are described in [AUTHORS.md](AUTHORS.md), which also lists the code added in the later revisions. Dependencies and attributions are listed in [THIRD_PARTY.md](THIRD_PARTY.md).

## Licence

No licence has been selected yet, and none is granted by this repository. A licence will be added only after all three authors have agreed on one; until then the default copyright rules apply.
