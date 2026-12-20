"""The router's data splits, shared by every script that trains a router.

Identical to scripts/train_router.py: a stratified train/test split by
dataset, then a stratified fit/val split inside train, both with the config's
seed. Indices refer to rows of the table load_cache returns (sorted by id).
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split


def router_splits(df, test_size=0.3, val_size=0.2, seed=0):
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=df["dataset"])
    fit, val = train_test_split(tr, test_size=val_size, random_state=seed,
                                stratify=df["dataset"].iloc[tr])
    return {"fit": np.sort(fit), "val": np.sort(val), "train": np.sort(tr), "test": np.sort(te)}


def split_labels(df, splits):
    """One label per row: fit, val or test."""
    lab = np.empty(len(df), dtype=object)
    lab[splits["fit"]] = "fit"; lab[splits["val"]] = "val"; lab[splits["test"]] = "test"
    return lab
