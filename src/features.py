"""Podział danych i obliczenie cech dla każdej reprezentacji.

Dla każdej reprezentacji zapisywane są:
  * folds — CV_FOLDS par (X_uczący_fałdu, y, X_walidacyjny_fałdu, y), w których
    reprezentacja była dopasowana wyłącznie na części uczącej fałdu,
  * full  — (X_train, y_train, X_test, y_test): reprezentacja dopasowana na
    całym zbiorze uczącym; zbiór testowy jest tylko transformowany.
"""
import time

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from config import CACHE, CV_FOLDS, SEED, TEST_SIZE
from data import load_dataset
from representations import REPRESENTATIONS

FEAT_DIR = CACHE / "features"


def split_indices(y):
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    return tr, te


def _fit_transform(rep_name, docs_tr, docs_te):
    rep = REPRESENTATIONS[rep_name][0]().fit(docs_tr)
    return rep.transform(docs_tr), rep.transform(docs_te), rep


def build_features(rep_name, force=False):
    path = FEAT_DIR / f"{rep_name}.joblib"
    if path.exists() and not force:
        return path
    _, tokens, labels = load_dataset()
    y = np.asarray(labels)
    tr, te = split_indices(y)
    docs = np.empty(len(tokens), dtype=object)
    docs[:] = tokens

    t0 = time.perf_counter()
    folds = []
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    for f_tr, f_va in skf.split(tr, y[tr]):
        a, b = tr[f_tr], tr[f_va]
        Xa, Xb, _ = _fit_transform(rep_name, list(docs[a]), list(docs[b]))
        folds.append((Xa, y[a], Xb, y[b]))
    Xtr, Xte, rep = _fit_transform(rep_name, list(docs[tr]), list(docs[te]))
    elapsed = time.perf_counter() - t0

    info = {"kind": rep.kind, "dim": Xtr.shape[1], "time_s": elapsed,
            "n_train": len(tr), "n_test": len(te)}
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"folds": folds, "full": (Xtr, y[tr], Xte, y[te]), "info": info}, path)
    print(f"[cechy] {rep_name:20s} wymiar={Xtr.shape[1]:>7}  {elapsed:6.1f}s")
    return path


if __name__ == "__main__":
    for name in REPRESENTATIONS:
        build_features(name, force=True)
