"""Generuje sprawozdanie report/sprawozdanie.pdf (reportlab) z wyników i wykresów."""
from pathlib import Path

import joblib
import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from classifiers import CLASSIFIERS
from config import CV_FOLDS, FIGURES, N_OPTUNA, N_RANDOM, REPORT, TEST_SIZE
from features import FEAT_DIR
from make_figures import METHOD_LABEL, METHODS, best_per_pair, fmt_params, load, slug
from representations import REPRESENTATIONS

# czcionka z polskimi znakami — DejaVu dostarczana razem z matplotlib
_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(_FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(_FONT_DIR / "DejaVuSans-Bold.ttf")))

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="DejaVu-Bold", fontSize=15, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="DejaVu-Bold", fontSize=12, spaceBefore=8)
P = ParagraphStyle("P", parent=ss["BodyText"], fontName="DejaVu", fontSize=9.5, leading=13,
                   alignment=TA_JUSTIFY)
SMALL = ParagraphStyle("S", parent=P, fontSize=7.5, leading=9.5, alignment=0)
CELL = ParagraphStyle("C", parent=SMALL, fontSize=7, leading=8.5)

WNIOSKI_FILE = REPORT / "wnioski.md"


def table(data, col_widths=None, header_bg="#1c5cab", font_size=7.5):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "DejaVu", font_size),
        ("FONT", (0, 0), (-1, 0), "DejaVu-Bold", font_size),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5fa")]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c9cfd8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return t


def img(path, width):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    return Image(str(path), width=width, height=width * h / w)


def space_desc(space):
    out = []
    for k, s in space.items():
        if s[0] == "cat":
            out.append(f"{k} ∈ {{{', '.join(map(str, s[1]))}}}")
        else:
            kind = "log-jednostajny" if s[0] == "log" else "całkowity"
            out.append(f"{k}: [{s[1]:g}, {s[2]:g}] ({kind}); siatka {s[3]}")
    return "<br/>".join(out)


def md_paragraphs(text):
    """Prosty konwerter: puste linie rozdzielają akapity, '- ' to punkty, **x** pogrubienie."""
    import re
    out = []
    for block in text.strip().split("\n\n"):
        block = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", block.strip())
        block = re.sub(r"`(.+?)`", r'<font face="Courier">\1</font>', block)
        if block.startswith("## "):
            out.append(Paragraph(block[3:], H2))
        elif block.startswith("- "):
            for item in block.split("\n- "):
                out.append(Paragraph("• " + item.lstrip("- ").replace("\n", " "), P))
        else:
            out.append(Paragraph(block.replace("\n", " "), P))
        out.append(Spacer(1, 3))
    return out


def build():
    df = load()
    best = best_per_pair(df)
    info = {r: joblib.load(FEAT_DIR / f"{r}.joblib")["info"] for r in REPRESENTATIONS}
    REPORT.mkdir(exist_ok=True)
    doc = SimpleDocTemplate(str(REPORT / "sprawozdanie.pdf"), pagesize=A4,
                            leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.5 * cm, title="Lab 4 — wektoryzacja tekstu i klasyfikacja sentymentu")
    W = A4[0] - 3.4 * cm
    s = []
    s.append(Paragraph("Laboratorium 4 — wektoryzacja tekstu i klasyfikacja sentymentu", H1))
    s.append(Paragraph("Przetwarzanie Języka Naturalnego · zadanie B (analiza sentymentu) · poziom 5.0", P))
    s.append(Spacer(1, 8))

    # 1. zbiór i preprocessing
    s.append(Paragraph("1. Zbiór danych i preprocessing", H2))
    n_tr = next(iter(info.values())).get("n_train", 8529)
    n_te = next(iter(info.values())).get("n_test", 2133)
    s += md_paragraphs("""
Zbiór **Sentence Polarity v1.0** (Pang i Lee, 2005), wczytany z NLTK (`sentence_polarity`): 10 662 zdania
z recenzji filmowych serwisu Rotten Tomatoes, po 5 331 pozytywnych (etykieta 1) i negatywnych (etykieta 0).
Zdania są krótkie — średnio 21 tokenów przed i 10,5 po preprocessingu.

Preprocessing (`src/data.py`): zamiana na małe litery; usunięcie interpunkcji i liczb; usunięcie końcówki
dopełniacza „'s”; usunięcie stopwords z listy NLTK (angielska); lematyzacja `WordNetLemmatizer` z tagami
części mowy z `nltk.pos_tag` (np. „destined” → „destine”, „boys” → „boy”). Wyjątek od usuwania stopwords:
negacje (not, no, nor, never oraz wszystkie formy z „n't” i „cannot”, sprowadzone do „not”) są zachowywane,
bo w analizie sentymentu odwracają wydźwięk („not funny”). Wszystkie reprezentacje korzystają z tego
samego tekstu po preprocessingu.

Podział: stratyfikowany, @TR@% zbiór uczący (@NTR@ zdań) / @TE@%
zbiór testowy (@NTE@ zdań), `random_state=42`. Zbiór testowy jest używany wyłącznie do końcowej oceny.
Strojenie odbywa się @CV@-krotną stratyfikowaną walidacją krzyżową na zbiorze uczącym; optymalizowana
metryka to F1 klasy pozytywnej. Każda reprezentacja (słownik, IDF, Word2Vec, Doc2Vec, standaryzacja) jest
dopasowywana wyłącznie na części uczącej danego fałdu, a na końcu — na całym zbiorze uczącym; dane walidacyjne
i testowe są tylko transformowane, więc nie ma wycieku informacji.
""".replace("@TR@", str(int((1 - TEST_SIZE) * 100))).replace("@TE@", str(int(TEST_SIZE * 100)))
        .replace("@NTR@", str(n_tr)).replace("@NTE@", str(n_te)).replace("@CV@", str(CV_FOLDS)))

    # 2. reprezentacje
    s.append(Paragraph("2. Reprezentacje tekstu", H2))
    rows = [["Reprezentacja", "Typ", "Wymiar", "Parametry"]]
    kinds = {"BoW": "rzadka", "TF-IDF słowny": "rzadka", "TF-IDF znakowy": "rzadka",
             "Word2Vec + średnia": "gęsta (uczona)", "Doc2Vec": "gęsta (uczona)", "GloVe + średnia": "gęsta (gotowa)"}
    for name, (_, desc) in REPRESENTATIONS.items():
        rows.append([name, kinds[name], str(info[name].get("dim", "")), Paragraph(desc, CELL)])
    s.append(table(rows, [3.2 * cm, 2.4 * cm, 1.4 * cm, W - 7 * cm]))
    s.append(Spacer(1, 4))
    s += md_paragraphs("""
Word2Vec (skip-gram) i Doc2Vec (PV-DBOW z równoczesnym uczeniem wektorów słów) są uczone od zera na zbiorze
uczącym (ok. 8,5 tys. krótkich zdań). Wektory Doc2Vec dla wszystkich dokumentów, również uczących, są
wyznaczane przez `infer_vector`, żeby rozkład cech był taki sam na zbiorze uczącym i testowym. Słowa spoza
słownika są pomijane przy uśrednianiu; zdanie bez znanych słów dostaje wektor zerowy. Reprezentacje gęste
są standaryzowane (`StandardScaler`).
""")

    # 3. klasyfikatory i przestrzenie
    s.append(Paragraph("3. Klasyfikatory i zakresy hiperparametrów", H2))
    s += md_paragraphs(f"""
Siedem klasyfikatorów, każdy uruchomiony na każdej z sześciu reprezentacji (42 pary). Naive Bayes to
`ComplementNB` dla reprezentacji rzadkich (cechy nieujemne) i `GaussianNB` dla gęstych. Z jednej definicji
przestrzeni wynikają wszystkie trzy metody strojenia: **random search** losuje {N_RANDOM} kandydatów
z rozkładów (log-jednostajny / całkowity / kategoryczny), **grid search** przegląda pełną siatkę (8–24 punktów),
**Optuna** wykonuje {N_OPTUNA} prób samplerem TPE. Kandydat jest oceniany średnim F1 z walidacji krzyżowej;
najlepsze parametry są użyte do uczenia na całym zbiorze uczącym i oceny na testowym. Ziarno losowości 42.
SVC z jądrem RBF i lasy losowe zostały pominięte ze względu na koszt na rzadkich macierzach z dziesiątkami
tysięcy cech (pojedyncze dopasowanie ~1,5 min na TF-IDF znakowym).
""")
    rows = [["Klasyfikator", "Przestrzeń przeszukiwania"]]
    for c in CLASSIFIERS:
        sp = CLASSIFIERS[c]["space"]
        if "sparse" in sp:
            desc = ("<b>rzadkie (ComplementNB):</b> " + space_desc(sp["sparse"]) +
                    "<br/><b>gęste (GaussianNB):</b> " + space_desc(sp["dense"]))
        else:
            desc = space_desc(sp)
        rows.append([c, Paragraph(desc, CELL)])
    s.append(table(rows, [3.4 * cm, W - 3.4 * cm]))

    # 4. wyniki
    s.append(PageBreak())
    s.append(Paragraph("4. Wyniki", H2))
    s += md_paragraphs("""
Mapa poniżej podsumowuje F1 na zbiorze testowym dla każdej pary reprezentacja × klasyfikator; z trzech metod
strojenia wybrano tę o najwyższym F1 z walidacji krzyżowej (wybór po CV, nie po teście). Pełna tabela
reprezentacja × klasyfikator × metoda strojenia jest w punkcie 4.2.
""")
    s.append(img(FIGURES / "f1_heatmap.png", W))
    s.append(Spacer(1, 6))

    # średnie
    piv = best.pivot(index="representation", columns="classifier", values="test_f1")
    rep_mean = piv.mean(axis=1).sort_values(ascending=False)
    clf_mean = piv.mean(axis=0).sort_values(ascending=False)
    rows = [["Reprezentacja", "śr. F1", "maks. F1"]] + [
        [r, f"{v:.4f}", f"{piv.loc[r].max():.4f}"] for r, v in rep_mean.items()]
    rows2 = [["Klasyfikator", "śr. F1", "maks. F1"]] + [
        [c, f"{v:.4f}", f"{piv[c].max():.4f}"] for c, v in clf_mean.items()]
    s.append(Table([[table(rows, [3.6 * cm, 1.6 * cm, 1.6 * cm]),
                     table(rows2, [3.6 * cm, 1.6 * cm, 1.6 * cm])]],
                   colWidths=[W / 2, W / 2]))
    s.append(Spacer(1, 6))
    top = best.sort_values("test_f1", ascending=False).head(8)
    rows = [["#", "Reprezentacja", "Klasyfikator", "Strojenie", "CV-F1", "Acc", "F1", "Parametry"]]
    for i, (_, r) in enumerate(top.iterrows(), 1):
        rows.append([str(i), r.representation, r.classifier, METHOD_LABEL[r.method], f"{r.cv_f1:.4f}",
                     f"{r.test_accuracy:.4f}", f"{r.test_f1:.4f}", Paragraph(fmt_params(r.best_params), CELL)])
    s.append(Paragraph("4.1. Najlepsze połączenia (zbiór testowy)", H2))
    s.append(table(rows, [0.6 * cm, 3 * cm, 3 * cm, 2.3 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm, W - 12.8 * cm]))

    # 4.2 pełna tabela
    s.append(PageBreak())
    s.append(Paragraph("4.2. Pełna tabela: reprezentacja × klasyfikator × metoda strojenia (zbiór testowy)", H2))
    head = ["Reprezentacja", "Klasyfikator"] + [f"{lab}\n{m}" for m in ("random", "grid", "Optuna")
                                                for lab in ("Acc", "F1")]
    rows = [head]
    for (rep, clf), g in df.groupby(["representation", "classifier"], observed=True):
        g = g.set_index("method")
        best_m = g["cv_f1"].idxmax()
        row = [rep, clf]
        for m in METHODS:
            acc, f1 = g.loc[m, "test_accuracy"], g.loc[m, "test_f1"]
            mark = "*" if m == best_m else ""
            row += [f"{acc:.4f}", f"{f1:.4f}{mark}"]
        rows.append(row)
    s.append(table(rows, [3.2 * cm, 3.2 * cm] + [(W - 6.4 * cm) / 6] * 6, font_size=7))
    s.append(Paragraph("* metoda z najwyższym CV-F1 dla danej pary (ta trafia do mapy F1). "
                       "Najlepsze hiperparametry każdego z 126 przebiegów: results/results_full.md.", SMALL))

    # 4.3 metody strojenia
    s.append(PageBreak())
    s.append(Paragraph("4.3. Porównanie metod strojenia: random search, grid search, Optuna", H2))
    s.append(img(FIGURES / "tuning_methods.png", W))
    meth = df.groupby("method", observed=True).agg(
        cv=("cv_f1", "mean"), test=("test_f1", "mean"), n=("n_trials", "sum"),
        t=("compute_time_s", "sum"))
    wins = best["method"].value_counts()
    rows = [["Metoda", "śr. CV-F1", "śr. test F1", "liczba prób", "czas obliczeń [min]", "najlepsza w parach"]]
    for m in METHODS:
        rows.append([METHOD_LABEL[m], f"{meth.loc[m, 'cv']:.4f}", f"{meth.loc[m, 'test']:.4f}",
                     str(meth.loc[m, "n"]), f"{meth.loc[m, 't'] / 60:.1f}", str(int(wins.get(m, 0)))])
    s.append(Spacer(1, 4))
    s.append(table(rows))
    s.append(Paragraph("„Najlepsza w parach” — w ilu z 42 par dana metoda dała najwyższe CV-F1 "
                       "(remisy rozstrzyga kolejność random → grid → Optuna). Czas obliczeń to suma czasów "
                       "pojedynczych dopasowań, niezależna od liczby wątków.", SMALL))
    s.append(Spacer(1, 6))
    s.append(img(FIGURES / "convergence.png", W))

    # 5. macierze pomyłek
    s.append(PageBreak())
    s.append(Paragraph("5. Macierze pomyłek", H2))
    s.append(Paragraph("Dla każdej reprezentacji macierze 7 klasyfikatorów po strojeniu metodą Optuna "
                       "(wiersze: klasa prawdziwa, kolumny: predykcja; 0 = negatywny, 1 = pozytywny). "
                       "Komplet 18 plików PNG (3 metody × 6 reprezentacji) jest w figures/confusion_matrices/.", P))
    for rep in REPRESENTATIONS:
        s.append(img(FIGURES / "confusion_matrices" / f"cm_optuna_{slug(rep)}.png", W * 0.92))

    # 6. wnioski
    s.append(PageBreak())
    s.append(Paragraph("6. Wnioski", H2))
    s += md_paragraphs(WNIOSKI_FILE.read_text(encoding="utf-8"))
    doc.build(s)
    print("zapisano", REPORT / "sprawozdanie.pdf")


if __name__ == "__main__":
    build()
