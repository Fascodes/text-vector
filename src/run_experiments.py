"""Główny eksperyment: 6 reprezentacji x 7 klasyfikatorów x 3 metody strojenia.

Dla każdego połączenia (reprezentacja, klasyfikator, metoda):
  1. strojenie hiperparametrów (średnie F1 z walidacji krzyżowej na zbiorze uczącym),
  2. ponowne uczenie z najlepszymi parametrami na całym zbiorze uczącym,
  3. ocena na zbiorze testowym: accuracy, F1, macierz pomyłek.

Wyniki cząstkowe trafiają do cache/raw/*.json (można przerwać i wznowić),
zbiorcze do results/.

Użycie:  python run_experiments.py [--jobs N] [--force]
"""
import argparse
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from classifiers import CLASSIFIERS, make_model, space_for
from config import CACHE, RESULTS
from features import FEAT_DIR, build_features
from representations import REPRESENTATIONS
from tuning import METHODS, tune

RAW = CACHE / "raw"
# najwolniejsze połączenia na początek kolejki — lepsze rozłożenie pracy na procesy
SLOW_FIRST = ["SGDClassifier", "RidgeClassifier", "KNN", "LinearSVC", "LogisticRegression",
              "Perceptron", "Naive Bayes"]


def _raw_path(rep, clf):
    safe = f"{rep}__{clf}".replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
    return RAW / f"{safe}.json"


def run_combo(rep_name, clf_name, force=False):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    out_path = _raw_path(rep_name, clf_name)
    if out_path.exists() and not force:
        return json.loads(out_path.read_text(encoding="utf-8"))

    feats = joblib.load(FEAT_DIR / f"{rep_name}.joblib")
    kind = feats["info"]["kind"]
    Xtr, ytr, Xte, yte = feats["full"]
    space = space_for(clf_name, kind)
    records = []
    for method in METHODS:
        params, cv_f1, trials, t_tune, t_compute = tune(method, clf_name, kind, space, feats["folds"])
        t0 = time.perf_counter()
        model = make_model(clf_name, kind, params).fit(Xtr, ytr)
        t_fit = time.perf_counter() - t0
        pred = model.predict(Xte)
        records.append({
            "representation": rep_name, "classifier": clf_name, "method": method,
            "estimator": type(model).__name__, "best_params": params,
            "cv_f1": cv_f1, "n_trials": len(trials), "tune_time_s": t_tune, "compute_time_s": t_compute, "fit_time_s": t_fit,
            "test_accuracy": float(accuracy_score(yte, pred)),
            "test_f1": float(f1_score(yte, pred)),
            "confusion_matrix": confusion_matrix(yte, pred, labels=[0, 1]).tolist(),
            "trial_scores": [s for _, s in trials],
        })
    RAW.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    best = max(records, key=lambda r: r["cv_f1"])
    print(f"[gotowe] {rep_name:20s} {clf_name:20s} test F1={best['test_f1']:.4f} "
          f"({sum(r['tune_time_s'] for r in records):.0f}s)", flush=True)
    return records


def save_results(records):
    RESULTS.mkdir(exist_ok=True)
    df = pd.DataFrame(records)
    rep_order = list(REPRESENTATIONS)
    clf_order = list(CLASSIFIERS)
    df["representation"] = pd.Categorical(df["representation"], rep_order, ordered=True)
    df["classifier"] = pd.Categorical(df["classifier"], clf_order, ordered=True)
    df["method"] = pd.Categorical(df["method"], list(METHODS), ordered=True)
    df = df.sort_values(["representation", "classifier", "method"]).reset_index(drop=True)

    flat = df.drop(columns=["trial_scores"]).copy()
    flat["best_params"] = flat["best_params"].map(lambda p: json.dumps(p, ensure_ascii=False))
    flat["confusion_matrix"] = flat["confusion_matrix"].map(json.dumps)
    flat.to_csv(RESULTS / "results_all.csv", index=False, encoding="utf-8")
    df.to_json(RESULTS / "results_all.json", orient="records", force_ascii=False, indent=1)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--force", action="store_true", help="policz od nowa (ignoruj cache)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    for rep in REPRESENTATIONS:
        build_features(rep, force=args.force)

    tasks = [(r, c) for c in SLOW_FIRST for r in REPRESENTATIONS]
    print(f"Połączeń: {len(tasks)} (x {len(METHODS)} metody strojenia), procesów: {args.jobs}")
    results = Parallel(n_jobs=args.jobs, verbose=0)(
        delayed(run_combo)(r, c, args.force) for r, c in tasks)
    df = save_results([rec for recs in results for rec in recs])
    print(f"\nCzas całkowity: {(time.perf_counter() - t0) / 60:.1f} min")
    best = df.loc[df["cv_f1"].groupby([df["representation"], df["classifier"]], observed=True).idxmax()]
    print(best.pivot(index="representation", columns="classifier", values="test_f1").round(4).to_string())


if __name__ == "__main__":
    main()
