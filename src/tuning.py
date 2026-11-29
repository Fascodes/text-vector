"""Trzy metody strojenia hiperparametrów na wspólnym protokole oceny.

Cechy dla każdego fałdu walidacji krzyżowej są policzone wcześniej
(reprezentacja dopasowana tylko na części uczącej fałdu), więc wszystkie
metody — random search, grid search i Optuna — oceniają kandydatów dokładnie
tak samo: średnie F1 z CV_FOLDS fałdów zbioru uczącego. Zbiór testowy nie
bierze udziału w strojeniu.
"""
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import optuna
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid, ParameterSampler

from classifiers import grid, make_model, optuna_suggest, random_distributions
from config import N_OPTUNA, N_RANDOM, SEED

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=ConvergenceWarning)


def _to_builtin(params):
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


# Uczenie modeli sklearn (libsvm, liblinear, drzewa, SGD) zwalnia GIL, więc
# fałdy i kandydaci mogą być liczeni równolegle w wątkach.
N_THREADS = 4


_compute = {"s": 0.0}   # suma czasów pojedynczych dopasowań (niezależna od liczby wątków)


def _fold_f1(clf_name, kind, params, fold):
    Xtr, ytr, Xva, yva = fold
    t0 = time.perf_counter()
    model = make_model(clf_name, kind, params).fit(Xtr, ytr)
    score = f1_score(yva, model.predict(Xva))
    _compute["s"] += time.perf_counter() - t0
    return score


def cv_score(clf_name, kind, params, folds):
    with ThreadPoolExecutor(len(folds)) as ex:
        return float(np.mean(list(ex.map(lambda f: _fold_f1(clf_name, kind, params, f), folds))))


def _evaluate_all(clf_name, kind, candidates, folds):
    """Ocena listy kandydatów: wszystkie pary (kandydat, fałd) równolegle."""
    candidates = [_to_builtin(p) for p in candidates]
    jobs = [(i, f) for i in range(len(candidates)) for f in folds]
    with ThreadPoolExecutor(N_THREADS) as ex:
        scores = list(ex.map(lambda j: _fold_f1(clf_name, kind, candidates[j[0]], j[1]), jobs))
    k = len(folds)
    return [(p, float(np.mean(scores[i * k:(i + 1) * k]))) for i, p in enumerate(candidates)]


def random_search(clf_name, kind, space, folds):
    cands = ParameterSampler(random_distributions(space), n_iter=N_RANDOM, random_state=SEED)
    return _evaluate_all(clf_name, kind, list(cands), folds)


def grid_search(clf_name, kind, space, folds):
    return _evaluate_all(clf_name, kind, list(ParameterGrid(grid(space))), folds)


# Optuna: próby sekwencyjnie (TPE korzysta z wyników poprzednich prób,
# a sekwencyjność zapewnia powtarzalność), fałdy równolegle.
def optuna_search(clf_name, kind, space, folds):
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lambda t: cv_score(clf_name, kind, optuna_suggest(t, space), folds), n_trials=N_OPTUNA)
    return [(_to_builtin(t.params), float(t.value)) for t in study.trials]


METHODS = {"random": random_search, "grid": grid_search, "optuna": optuna_search}


def tune(method, clf_name, kind, space, folds):
    """Zwraca (najlepsze parametry, najlepsze CV-F1, historia prób,
    czas zegarowy [s], sumaryczny czas obliczeń [s])."""
    _compute["s"] = 0.0
    t0 = time.perf_counter()
    trials = METHODS[method](clf_name, kind, space, folds)
    elapsed = time.perf_counter() - t0
    best_params, best_score = max(trials, key=lambda x: x[1])
    return best_params, best_score, trials, elapsed, _compute["s"]
