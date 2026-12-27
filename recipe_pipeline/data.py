"""Loading and deterministic preparation of the recipe table (ADDED IN THE REVISION).

Nothing here learns from the data: it only parses and normalises fields, so it can safely be
applied to the whole table before splitting.
"""
import ast
import hashlib
import re

import pandas as pd

TEXT_COLUMNS = ["name_t", "desc_t", "tags_t", "ingr_t", "steps_t"]
NUMERIC_COLUMNS = ["n_steps", "desc_words", "has_amp", "date", "n_ingredients"]
EXPECTED = ["chef_id", "recipe_name", "data", "tags", "steps", "description", "ingredients", "n_ingredients"]


def sha256_of(path):
    """Fingerprint of the data file, recorded in the results so a rerun can be matched to it."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_list(s):
    try:
        out = ast.literal_eval(s)
        return out if isinstance(out, list) else []
    except Exception:
        return []


def _norm(t):
    return re.sub(r"\s+", " ", t.lower().strip()).strip(",;.:!")


def prepare_frame(df):
    """Return a frame with normalised text columns and numeric columns (no label information)."""
    missing = [c for c in EXPECTED if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    out = pd.DataFrame(index=df.index)
    out["name_t"] = df["recipe_name"].astype(str).map(_norm)
    out["desc_t"] = df["description"].astype(str).map(_norm)
    out["tags_t"] = df["tags"].map(lambda s: " ".join(sorted({_norm(x) for x in _parse_list(s) if isinstance(x, str) and x.strip()})))
    out["ingr_t"] = df["ingredients"].map(lambda s: " ".join(sorted({_norm(x) for x in _parse_list(s) if isinstance(x, str) and x.strip()})))
    out["steps_t"] = df["steps"].map(lambda s: " ".join(_norm(x) for x in _parse_list(s) if isinstance(x, str) and x.strip()))
    out["n_steps"] = df["steps"].map(lambda s: len(_parse_list(s)))
    out["desc_words"] = df["description"].astype(str).map(lambda x: len(x.split()))
    text_cols = ["recipe_name", "tags", "steps", "description", "ingredients"]
    out["has_amp"] = df[text_cols].astype(str).apply(lambda col: col.str.contains("&", regex=False)).any(axis=1).astype(int)
    out["date"] = df["data"].map(lambda s: int(s.split("/")[2] + s.split("/")[1]))
    out["n_ingredients"] = df["n_ingredients"].astype(int)
    return out


def load_train(path):
    """Read the semicolon-separated course file and return (features, labels)."""
    raw = pd.read_csv(path, sep=";")
    return prepare_frame(raw), raw["chef_id"].to_numpy()
