"""Siedem klasyfikatorów i ich przestrzenie hiperparametrów.

Dla każdego parametru definiujemy jedną przestrzeń, z której wyprowadzane są
wszystkie trzy metody strojenia, żeby porównanie było uczciwe:
  * random search — rozkład ciągły/dyskretny (loguniform, randint, wybór),
  * grid search   — kilka punktów z tego samego zakresu,
  * Optuna (TPE)  — trial.suggest_* z tym samym zakresem.

Spec parametru: ("log", lo, hi, siatka) | ("int", lo, hi, siatka) |
                ("cat", [opcje])  (siatka = wszystkie opcje)
"""
from scipy.stats import loguniform, randint
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import ComplementNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC

from config import SEED


def _nb(kind, **p):
    return ComplementNB(**p) if kind == "sparse" else GaussianNB(**p)


CLASSIFIERS = {
    # Naive Bayes: ComplementNB dla rzadkich (cechy nieujemne), GaussianNB dla gęstych
    "Naive Bayes": {
        "make": _nb,
        "space": {
            "sparse": {"alpha": ("log", 1e-3, 10.0, [0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0])},
            "dense": {"var_smoothing": ("log", 1e-12, 1e-1,
                                        [1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1])},
        },
    },
    "LogisticRegression": {
        "make": lambda kind, **p: LogisticRegression(solver="liblinear", max_iter=2000,
                                                     random_state=SEED, **p),
        "space": {"C": ("log", 1e-3, 1e2, [0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0]),
                  # sklearn >= 1.8: l1_ratio=0 -> kara L2, l1_ratio=1 -> kara L1
                  "l1_ratio": ("cat", [0.0, 1.0])},
    },
    "LinearSVC": {
        "make": lambda kind, **p: LinearSVC(max_iter=10000, random_state=SEED, **p),
        "space": {"C": ("log", 1e-3, 1e1, [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]),
                  "loss": ("cat", ["hinge", "squared_hinge"])},
    },
    "SVC (RBF)": {
        "make": lambda kind, **p: SVC(kernel="rbf", cache_size=1000, random_state=SEED, **p),
        "space": {"C": ("log", 1e-1, 1e2, [0.3, 1.0, 3.0, 10.0]),
                  "gamma": ("log", 1e-4, 1e1, [0.001, 0.01, 0.1, 1.0])},
    },
    "KNN": {
        "make": lambda kind, **p: KNeighborsClassifier(algorithm="brute", **p),
        "space": {"n_neighbors": ("int", 1, 75, [5, 15, 35, 75]),
                  "weights": ("cat", ["uniform", "distance"]),
                  "metric": ("cat", ["cosine", "euclidean"])},
    },
    "RandomForest": {
        "make": lambda kind, **p: RandomForestClassifier(random_state=SEED, n_jobs=1, **p),
        "space": {"n_estimators": ("int", 50, 300, [100, 200]),
                  "max_features": ("cat", ["sqrt", "log2"]),
                  "min_samples_leaf": ("int", 1, 10, [1, 3, 8])},
    },
    "SGDClassifier": {
        "make": lambda kind, **p: SGDClassifier(max_iter=100, tol=1e-4, random_state=SEED, **p),
        "space": {"loss": ("cat", ["hinge", "log_loss", "modified_huber"]),
                  "alpha": ("log", 1e-6, 1e-1, [1e-5, 1e-4, 1e-3, 1e-2]),
                  "penalty": ("cat", ["l2", "elasticnet"])},
    },
}


def space_for(clf_name, kind):
    sp = CLASSIFIERS[clf_name]["space"]
    return sp[kind] if kind in sp else sp


def make_model(clf_name, kind, params):
    return CLASSIFIERS[clf_name]["make"](kind, **params)


def random_distributions(space):
    out = {}
    for name, spec in space.items():
        if spec[0] == "log":
            out[name] = loguniform(spec[1], spec[2])
        elif spec[0] == "int":
            out[name] = randint(spec[1], spec[2] + 1)
        else:
            out[name] = list(spec[1])
    return out


def grid(space):
    return {name: list(spec[1]) if spec[0] == "cat" else list(spec[3]) for name, spec in space.items()}


def optuna_suggest(trial, space):
    p = {}
    for name, spec in space.items():
        if spec[0] == "log":
            p[name] = trial.suggest_float(name, spec[1], spec[2], log=True)
        elif spec[0] == "int":
            p[name] = trial.suggest_int(name, spec[1], spec[2])
        else:
            p[name] = trial.suggest_categorical(name, list(spec[1]))
    return p
