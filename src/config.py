"""Wspólne stałe eksperymentu."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"          # przetworzony korpus, wyniki cząstkowe (nie wersjonowane)
RESULTS = ROOT / "results"      # tabele wyników (wersjonowane)
FIGURES = ROOT / "figures"      # macierze pomyłek PNG
REPORT = ROOT / "report"

SEED = 42
TEST_SIZE = 0.2                 # podział uczący / testowy (stratyfikowany)
CV_FOLDS = 3                    # walidacja krzyżowa w strojeniu (tylko na zbiorze uczącym)
SCORING = "f1"                  # metryka optymalizowana w strojeniu (klasa pozytywna = 1)

N_RANDOM = 20                   # liczba prób random search
N_OPTUNA = 30                   # liczba prób Optuny (TPE)
# grid search: liczba punktów wynika z siatek zdefiniowanych w classifiers.py (12-24)
