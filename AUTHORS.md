# Authors

This project was developed collaboratively by a group of three students for the *Natural Language* course (2025/26, MEIC, Instituto Superior Técnico, University of Lisbon):

- Eduardo Cardoso
- Martim Rito
- Tiago Santos

The original repository was shared by the group. Its history is not included in this snapshot.

## Who worked on what

The table was reconstructed from the commit messages of the original repository (30 commits in total: 14 under Tiago Santos's two Git identities, 10 by Martim Rito, 6 by Eduardo Cardoso). It is **indicative only**. Line-level attribution was not possible, because the notebooks were re-saved and renamed in cleanup commits, and it does not capture pair work, discussions or the written report. The authors should review and correct it before publication.

| Area | Contributor(s), according to the commit history |
|---|---|
| Analysis of `n_ingredients`, `date`, ingredients and tags; analysis of the title variable | Eduardo Cardoso |
| Embedding analysis for name and description, adding embeddings to the dataset, first decision-tree model tests | Eduardo Cardoso |
| Initial data, description analysis (TF-IDF, sentiment analysis), written conclusions, embedding runs and best embedding model, adding features to the dataframe, the `&` flag column | Tiago Santos |
| Cleanup and final version of the repository | Tiago Santos |
| Evaluation of the `steps` feature, TF-IDF analysis of tags and ingredients, correction of the step-count function | Martim Rito |
| Training accuracies in the description analysis, general model notebook on the new dataset, use of the `has_&` feature in the tree models | Martim Rito |
| Deep-learning models on both datasets, generation of the predictions file, corrections to the tree and deep-learning notebooks | Martim Rito |

## Changes after the course submission

All three authors agreed to the publication of this repository.

### Portfolio preparation

This repository is a cleaned snapshot prepared after the course. Compared with the original submission:

- The datasets, the processed tables, the error listing, the predictions file, the course statement and the report were removed (see `data/README.md`).
- The notebooks were kept as they are, with one clarification markdown cell added at the top of six of them (04, 05 trees, 05 deep learning, 06, 07, 08) describing known issues, and one correction in notebook 06, where the training accuracy (100%) was labelled "Test Accuracy" and the 94.5% hold-out accuracy was shown as 95% validation accuracy. No code cell was modified.
- Added by the person preparing this version, not by the course group: `README.md`, `AUTHORS.md`, `THIRD_PARTY.md`, `requirements.txt`, `.gitignore`, `data/README.md`, `scripts/leakage_check.py`, `scripts/make_figures.py`, `tests/`, and the figures `embedding-finetuning-validation.png` and `leakage-protocols.png`. The confusion matrix image comes from an output stored in the original notebooks.

### Methodological revision (corrected evaluation pipeline)

Added later, **not part of the original academic submission and not written by the course group**: the package `recipe_pipeline/` (`data.py`, `transformers.py`, `models.py`, `evaluate.py`, `run_experiment.py`, `report.py`), `tests/test_recipe_pipeline.py`, `results/corrected/` (aggregate metrics only), and the figures `corrected-model-comparison.png`, `corrected-confusion-matrix-test.png` and `negative-control-shuffled-labels.png`. The original notebooks were not modified in this revision. Each module of the package states in its docstring that it was added in the revision.

## Licence

No licence has been chosen. Until all three authors agree on one, the default copyright rules apply and no permission to reuse the code is granted by this repository.
