# Data

The course data is **not included** in this repository. It was adapted by the course staff from a public recipe dataset, and its redistribution terms have not been confirmed, so neither the original files nor anything derived from them (processed tables, error listings, predictions) is published here.

To run the notebooks, obtain `train.csv` and `test-no-labels.csv` from the course material and place them as:

```
data/raw/train.csv
data/raw/test-no-labels.csv
```

Both files are semicolon-separated (`sep=';'`). The training file has the columns `chef_id`, `recipe_name`, `data` (date, `dd/mm/yyyy`), `tags`, `steps`, `description`, `ingredients` (the three list columns are stored as Python-style list strings) and `n_ingredients`. The test file has the same columns without `chef_id`.

Notebook 04 writes `data/processed/train_processed_dataset.csv`, notebook 07 writes `data/processed/test_processed_dataset.csv`, and notebook 08 writes `data/results.txt`. All of these paths are git-ignored.
