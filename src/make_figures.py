"""Tabele (Markdown) i wykresy (PNG) z wyników results/results_all.json.

  figures/confusion_matrices/cm_<metoda>_<reprezentacja>.png — 7 macierzy pomyłek na plik
  figures/f1_heatmap.png      — test F1 reprezentacja x klasyfikator (najlepsza metoda wg CV)
  figures/tuning_methods.png  — porównanie random search / grid search / Optuna
  figures/convergence.png     — najlepsze CV-F1 w funkcji numeru próby
  results/*.md                — tabele do README i sprawozdania
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from classifiers import CLASSIFIERS
from config import FIGURES, RESULTS
from representations import REPRESENTATIONS

REPS, CLFS = list(REPRESENTATIONS), list(CLASSIFIERS)
METHODS = ["random", "grid", "optuna"]
METHOD_LABEL = {"random": "random search", "grid": "grid search", "optuna": "Optuna (TPE)"}
METHOD_COLOR = {"random": "#2a78d6", "grid": "#eb6834", "optuna": "#1baf7a"}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def slug(s):
    return (s.lower().replace(" + ", "_").replace(" ", "_").replace("ł", "l").replace("ś", "s")
            .replace("(", "").replace(")", "").replace("-", ""))


def load():
    df = pd.read_json(RESULTS / "results_all.json", orient="records")
    df["representation"] = pd.Categorical(df["representation"], REPS, ordered=True)
    df["classifier"] = pd.Categorical(df["classifier"], CLFS, ordered=True)
    df["method"] = pd.Categorical(df["method"], METHODS, ordered=True)
    return df.sort_values(["representation", "classifier", "method"]).reset_index(drop=True)


def best_per_pair(df):
    """Dla każdej pary (reprezentacja, klasyfikator) metoda z najwyższym CV-F1.

    Wybór po CV, nie po wyniku testowym — inaczej test przestaje być niezależny.
    """
    idx = df.groupby(["representation", "classifier"], observed=True)["cv_f1"].idxmax()
    return df.loc[idx]


# ---------------------------------------------------------------- macierze pomyłek
def plot_confusion(df):
    out = FIGURES / "confusion_matrices"
    out.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        for rep in REPS:
            sub = df[(df.method == method) & (df.representation == rep)]
            fig, axes = plt.subplots(2, 4, figsize=(12, 6.2))
            for ax, (_, r) in zip(axes.flat, sub.iterrows()):
                cm = np.array(r.confusion_matrix)
                ax.imshow(cm, cmap=BLUES, vmin=0, vmax=cm.sum() / 2)
                for (i, j), v in np.ndenumerate(cm):
                    ax.text(j, i, str(v), ha="center", va="center", fontsize=11,
                            color="white" if v > cm.sum() / 4 else INK)
                ax.set_xticks([0, 1], ["neg (0)", "poz (1)"])
                ax.set_yticks([0, 1], ["neg (0)", "poz (1)"])
                ax.set_xlabel("predykcja")
                ax.set_ylabel("prawda")
                ax.spines[:].set_visible(False)
                ax.set_title(f"{r.classifier}\nacc={r.test_accuracy:.3f}  F1={r.test_f1:.3f}", fontsize=9)
            axes.flat[-1].axis("off")
            fig.suptitle(f"Macierze pomyłek (zbiór testowy) — {rep}, strojenie: {METHOD_LABEL[method]}",
                         fontsize=11, color=INK)
            fig.tight_layout()
            fig.savefig(out / f"cm_{method}_{slug(rep)}.png")
            plt.close(fig)


# ---------------------------------------------------------------- mapa F1
def plot_heatmap(best):
    piv = best.pivot(index="representation", columns="classifier", values="test_f1").loc[REPS, CLFS]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    lo, hi = np.floor(piv.values.min() * 50) / 50, piv.values.max()
    ax.imshow(piv.values, cmap=BLUES, vmin=lo, vmax=hi, aspect="auto")
    for (i, j), v in np.ndenumerate(piv.values):
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9,
                color="white" if (v - lo) / (hi - lo) > 0.55 else INK)
    ax.set_xticks(range(len(CLFS)), CLFS, rotation=20, ha="right")
    ax.set_yticks(range(len(REPS)), REPS)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("F1 na zbiorze testowym (dla każdej pary metoda strojenia o najwyższym CV-F1)",
                 fontsize=10, loc="left")
    fig.savefig(FIGURES / "f1_heatmap.png")
    plt.close(fig)


# ---------------------------------------------------------------- metody strojenia
def plot_tuning(df):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    # (a) średni test F1 per reprezentacja i metoda (dot plot)
    ax = axes[0]
    agg = df.groupby(["representation", "method"], observed=True)["test_f1"].mean().unstack()
    y = np.arange(len(REPS))
    for k, m in enumerate(METHODS):
        ax.scatter(agg[m].values, y + (k - 1) * 0.22, s=36, color=METHOD_COLOR[m],
                   edgecolor="white", linewidth=1.5, label=METHOD_LABEL[m], zorder=3)
    ax.set_yticks(y, REPS)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("średnie F1 testowe (7 klasyfikatorów)")
    ax.set_title("(a) jakość wg reprezentacji", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    # (b) różnica CV-F1 względem random search (rozkład po 42 parach)
    ax = axes[1]
    piv = df.pivot_table(index=["representation", "classifier"], columns="method",
                         values="cv_f1", observed=True)
    data = [(piv["grid"] - piv["random"]).values * 100, (piv["optuna"] - piv["random"]).values * 100]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.5, patch_artist=True,
                    medianprops=dict(color=INK, linewidth=1.5))
    for patch, m in zip(bp["boxes"], ["grid", "optuna"]):
        patch.set_facecolor(METHOD_COLOR[m])
        patch.set_alpha(0.55)
        patch.set_edgecolor(METHOD_COLOR[m])
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks([1, 2], ["grid − random", "Optuna − random"])
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("różnica najlepszego CV-F1 [pkt proc.]")
    ax.set_title("(b) zysk względem random search", loc="left", fontsize=10)

    # (c) sumaryczny czas obliczeń
    ax = axes[2]
    tot = df.groupby("method", observed=True)["compute_time_s"].sum() / 60
    trials = df.groupby("method", observed=True)["n_trials"].sum()
    bars = ax.barh(range(3), tot[METHODS].values, height=0.55,
                   color=[METHOD_COLOR[m] for m in METHODS])
    for b, m in zip(bars, METHODS):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2,
                f"  {b.get_width():.0f} min / {trials[m]} prób", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(3), [METHOD_LABEL[m] for m in METHODS])
    ax.invert_yaxis()
    ax.set_xlim(0, tot.max() * 1.45)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("suma czasu dopasowań modeli [min]")
    ax.set_title("(c) koszt strojenia (wszystkie 42 pary)", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "tuning_methods.png")
    plt.close(fig)


def plot_convergence(df, pairs):
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.3 * len(pairs), 3.3), sharey=False)
    for ax, (rep, clf) in zip(axes, pairs):
        for m in METHODS:
            r = df[(df.representation == rep) & (df.classifier == clf) & (df.method == m)].iloc[0]
            best = np.maximum.accumulate(r.trial_scores)
            ax.step(np.arange(1, len(best) + 1), best, where="post", color=METHOD_COLOR[m],
                    linewidth=2, label=METHOD_LABEL[m])
        ax.set_title(f"{rep}\n{clf}", fontsize=9, loc="left")
        ax.set_xlabel("numer próby")
        ax.grid(color=GRID)
    axes[0].set_ylabel("najlepsze dotąd CV-F1")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Zbieżność metod strojenia (kolejność prób grid search = kolejność siatki)",
                 fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / "convergence.png")
    plt.close(fig)


# ---------------------------------------------------------------- tabele
def fmt_params(p):
    out = []
    for k, v in p.items():
        out.append(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}")
    return ", ".join(out)


def write_tables(df, best):
    cols = ["representation", "classifier", "method", "cv_f1", "test_accuracy", "test_f1", "best_params"]
    full = df[cols].copy()
    full["method"] = full["method"].map(METHOD_LABEL)
    full["best_params"] = full["best_params"].map(fmt_params)
    full.columns = ["Reprezentacja", "Klasyfikator", "Strojenie", "CV-F1", "Accuracy", "F1", "Najlepsze parametry"]
    (RESULTS / "results_full.md").write_text(full.to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")

    piv = df.pivot_table(index=["representation", "classifier"], columns="method",
                         values=["test_accuracy", "test_f1"], observed=True)
    rows = []
    for (rep, clf), r in piv.iterrows():
        row = {"Reprezentacja": rep, "Klasyfikator": clf}
        for m in METHODS:
            row[f"Acc {m}"] = r[("test_accuracy", m)]
            row[f"F1 {m}"] = r[("test_f1", m)]
        rows.append(row)
    (RESULTS / "results_wide.md").write_text(
        pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")

    pv = best.pivot(index="representation", columns="classifier", values="test_f1").loc[REPS, CLFS]
    pv["średnia"] = pv.mean(axis=1)
    pv.loc["średnia"] = pv.mean(axis=0)
    (RESULTS / "f1_matrix.md").write_text(pv.to_markdown(floatfmt=".4f"), encoding="utf-8")

    meth = df.groupby("method", observed=True).agg(
        sredni_cv_f1=("cv_f1", "mean"), sredni_test_f1=("test_f1", "mean"),
        proby=("n_trials", "sum"), czas_obliczen_min=("compute_time_s", lambda s: s.sum() / 60),
        czas_zegarowy_min=("tune_time_s", lambda s: s.sum() / 60))
    wins = best["method"].value_counts()
    meth["najlepsza_w_parach"] = [int(wins.get(m, 0)) for m in meth.index]
    meth.index = [METHOD_LABEL[m] for m in meth.index]
    (RESULTS / "tuning_summary.md").write_text(meth.to_markdown(floatfmt=".4f"), encoding="utf-8")


def main():
    FIGURES.mkdir(exist_ok=True)
    df = load()
    best = best_per_pair(df)
    write_tables(df, best)
    plot_confusion(df)
    plot_heatmap(best)
    plot_tuning(df)
    top = best.sort_values("test_f1", ascending=False)
    pairs = [("TF-IDF słowny", "LogisticRegression"), ("TF-IDF znakowy", "LinearSVC"),
             ("GloVe + średnia", "Perceptron"), ("Doc2Vec", "KNN")]
    plot_convergence(df, pairs)
    print(top[["representation", "classifier", "method", "cv_f1", "test_accuracy", "test_f1"]]
          .head(10).to_string(index=False))


if __name__ == "__main__":
    main()
