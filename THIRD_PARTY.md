# Third-party software, models and data

No third-party source code is copied into this repository. It imports the libraries below, which are installed separately (`requirements.txt`, unpinned).

## Python packages

| Package | Used for | Licence |
|---|---|---|
| pandas, NumPy, SciPy, scikit-learn | Data handling, TF-IDF, decision trees, random forests, metrics, SVM | BSD-3-Clause (read from local package metadata) |
| Matplotlib | Plots | Matplotlib licence (PSF-based; read from local package metadata) |
| seaborn | Plots in the analysis notebooks | BSD-3-Clause (declared upstream, not verified here) |
| XGBoost | Best classical model | Apache-2.0 (declared upstream, not verified here) |
| TensorFlow / Keras | Feed-forward networks | Apache-2.0 (declared upstream, not verified here) |
| PyTorch, sentence-transformers, datasets | Embedding models and fine-tuning | BSD-style, Apache-2.0 and Apache-2.0 respectively (declared upstream, not verified here) |
| NLTK (VADER lexicon) | Sentiment features in notebook 03 | Apache-2.0 for NLTK; the VADER lexicon has its own licence (declared upstream, not verified here) |
| JupyterLab | Running the notebooks | BSD-3-Clause (declared upstream, not verified here) |

## Pretrained models

The notebooks download these models from the Hugging Face Hub at run time; no weights are stored here. Their licences were **not verified** and should be checked on each model card before any redistribution of derived weights.

- `intfloat/multilingual-e5-base` (the model that was fine-tuned in the experiments)
- `sentence-transformers/all-MiniLM-L6-v2`
- `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`
- `distiluse-base-multilingual-cased-v2`

The fine-tuned checkpoints produced in the original experiments are **not included** (they are also git-ignored in the original repository).

## Data

The recipe dataset was adapted by the course staff from a public recipe dataset ("a real dataset from Kaggle", according to the course statement). The underlying source appears consistent with the Food.com recipes data, but that was not confirmed, and its licence and redistribution terms were not found. **No data file from the course is included.** Anyone using this code must obtain the data from the course material and respect the terms of the original source.

## Material deliberately not included

The course statement and templates, the group's written report (which carries personal and group identification and follows the course template), and the course slides.
