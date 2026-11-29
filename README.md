# Lab 4 — wektoryzacja tekstu i klasyfikacja sentymentu

**Zadanie B — analiza sentymentu, poziom 5.0** (6 reprezentacji × 7 klasyfikatorów × 3 metody strojenia:
random search, grid search, Optuna). Sprawozdanie: [report/sprawozdanie.pdf](report/sprawozdanie.pdf).

## Zbiór danych

Sentence Polarity v1.0 (Pang i Lee, 2005) — 10 662 zdania z recenzji filmowych, 50% / 50%;
pozytywny = 1, negatywny = 0. Zbiór pobiera się automatycznie z NLTK (`nltk.download("sentence_polarity")`),
nie jest dołączony do repozytorium.

## Uruchomienie

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd src
python run_experiments.py      # preprocessing, cechy, strojenie i ocena (wyniki -> results/)
python make_figures.py         # macierze pomyłek i wykresy (-> figures/), tabele (-> results/*.md)
python build_report.py         # sprawozdanie (-> report/sprawozdanie.pdf)
```

Pierwsze uruchomienie pobiera dane NLTK i wektory GloVe (`glove-wiki-gigaword-100`, ok. 130 MB, przez
`gensim.downloader`). Cechy i wyniki cząstkowe są zapisywane w `cache/`, więc przerwane obliczenia można
wznowić; `--force` liczy wszystko od nowa, `--jobs N` ustawia liczbę procesów.

## Procedura

1. **Preprocessing** (`src/data.py`): lowercase, usunięcie interpunkcji/liczb, usunięcie stopwords (NLTK),
   lematyzacja WordNet z tagami części mowy. Negacje (not, no, nor, never, formy z „n't”, cannot → `not`)
   nie są usuwane, bo odwracają sentyment.
2. **Podział**: stratyfikowany 80% / 20% (`random_state=42`); zbiór testowy służy tylko do końcowej oceny.
3. **Reprezentacje** (`src/representations.py`), dopasowywane wyłącznie na danych uczących
   (w każdym fałdzie CV osobno):

   | Reprezentacja | Typ | Parametry |
   |---|---|---|
   | BoW | rzadka | `CountVectorizer(min_df=2)` |
   | TF-IDF słowny | rzadka | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` |
   | TF-IDF znakowy | rzadka | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)` |
   | Word2Vec + średnia | gęsta | `Word2Vec(vector_size=100, window=5, min_count=2, sg=1, epochs=30)`, średnia wektorów słów |
   | Doc2Vec | gęsta | `Doc2Vec(dm=0, dbow_words=1, vector_size=100, epochs=40)`, `infer_vector` |
   | GloVe + średnia | gotowa | `glove-wiki-gigaword-100`, średnia wektorów słów |

   Reprezentacje gęste są standaryzowane (`StandardScaler`).
4. **Klasyfikatory** (`src/classifiers.py`): Naive Bayes (ComplementNB dla rzadkich, GaussianNB dla gęstych),
   LogisticRegression, LinearSVC, RidgeClassifier, KNN, SGDClassifier, Perceptron.
5. **Strojenie** (`src/tuning.py`): ta sama przestrzeń dla trzech metod — random search (20 prób),
   grid search (pełna siatka, 8–24 punktów), Optuna TPE (30 prób). Kryterium: średnie F1 z 3-krotnej
   stratyfikowanej walidacji krzyżowej na zbiorze uczącym. Najlepsze parametry → uczenie na całym
   zbiorze uczącym → accuracy, F1 i macierz pomyłek na zbiorze testowym.

## Wyniki

Wszystkie liczby dotyczą **zbioru testowego** (2 133 zdania). Pełne wyniki 126 przebiegów (z najlepszymi
hiperparametrami i macierzami pomyłek): [results/results_full.md](results/results_full.md),
[results/results_all.csv](results/results_all.csv).

**Najlepsze połączenie:** TF-IDF słowny + SGDClassifier (grid search; `alpha=0.001, loss=modified_huber, penalty=l2`)
— accuracy **0,769**, F1 **0,771**. Tuż za nim TF-IDF słowny + LogisticRegression (Optuna) i + RidgeClassifier
(F1 ≈ 0,767).

### F1: reprezentacja × klasyfikator

Dla każdej pary pokazano wynik metody strojenia z najwyższym CV-F1 (wybór po walidacji, nie po teście).

| representation     |   Naive Bayes |   LogisticRegression |   LinearSVC |   RidgeClassifier |    KNN |   Perceptron |   SGDClassifier |   średnia |
|:-------------------|--------------:|---------------------:|------------:|------------------:|-------:|-------------:|----------------:|----------:|
| BoW                |        0.7585 |               0.7535 |      0.7558 |            0.7532 | 0.6541 |       0.7149 |          0.7544 |    0.7349 |
| TF-IDF słowny      |        0.7605 |               0.7671 |      0.7592 |            0.7662 | 0.7422 |       0.7248 |          0.7705 |    0.7558 |
| TF-IDF znakowy     |        0.7569 |               0.7644 |      0.7628 |            0.7608 | 0.7491 |       0.7308 |          0.7538 |    0.7541 |
| Word2Vec + średnia |        0.6657 |               0.7038 |      0.6971 |            0.7017 | 0.6809 |       0.6009 |          0.6955 |    0.6779 |
| Doc2Vec            |        0.6896 |               0.7072 |      0.7061 |            0.7057 | 0.6939 |       0.6410 |          0.7110 |    0.6935 |
| GloVe + średnia    |        0.6936 |               0.7339 |      0.7295 |            0.7298 | 0.7120 |       0.6259 |          0.7299 |    0.7078 |
| średnia            |        0.7208 |               0.7383 |      0.7351 |            0.7362 | 0.7054 |       0.6731 |          0.7358 |    0.7207 |

![F1](figures/f1_heatmap.png)

### Accuracy i F1 dla każdej metody strojenia

<details><summary>Tabela 42 × 3 (rozwiń)</summary>

| Reprezentacja      | Klasyfikator       |   Acc random |   F1 random |   Acc grid |   F1 grid |   Acc optuna |   F1 optuna |
|:-------------------|:-------------------|-------------:|------------:|-----------:|----------:|-------------:|------------:|
| BoW                | Naive Bayes        |       0.7600 |      0.7585 |     0.7590 |    0.7573 |       0.7600 |      0.7585 |
| BoW                | LogisticRegression |       0.7539 |      0.7534 |     0.7557 |    0.7564 |       0.7534 |      0.7535 |
| BoW                | LinearSVC          |       0.7534 |      0.7547 |     0.7557 |    0.7562 |       0.7553 |      0.7558 |
| BoW                | RidgeClassifier    |       0.7562 |      0.7568 |     0.7562 |    0.7568 |       0.7529 |      0.7532 |
| BoW                | KNN                |       0.6765 |      0.6480 |     0.6728 |    0.6431 |       0.6817 |      0.6541 |
| BoW                | Perceptron         |       0.7089 |      0.7105 |     0.7131 |    0.7121 |       0.7192 |      0.7149 |
| BoW                | SGDClassifier      |       0.7525 |      0.7540 |     0.7534 |    0.7535 |       0.7557 |      0.7544 |
| TF-IDF słowny      | Naive Bayes        |       0.7623 |      0.7630 |     0.7628 |    0.7631 |       0.7600 |      0.7605 |
| TF-IDF słowny      | LogisticRegression |       0.7679 |      0.7690 |     0.7679 |    0.7666 |       0.7675 |      0.7671 |
| TF-IDF słowny      | LinearSVC          |       0.7675 |      0.7660 |     0.7675 |    0.7660 |       0.7618 |      0.7592 |
| TF-IDF słowny      | RidgeClassifier    |       0.7679 |      0.7662 |     0.7647 |    0.7630 |       0.7679 |      0.7681 |
| TF-IDF słowny      | KNN                |       0.7482 |      0.7482 |     0.7450 |    0.7470 |       0.7417 |      0.7422 |
| TF-IDF słowny      | Perceptron         |       0.7332 |      0.7317 |     0.7281 |    0.7182 |       0.7234 |      0.7248 |
| TF-IDF słowny      | SGDClassifier      |       0.7665 |      0.7675 |     0.7693 |    0.7705 |       0.7647 |      0.7654 |
| TF-IDF znakowy     | Naive Bayes        |       0.7539 |      0.7543 |     0.7534 |    0.7544 |       0.7567 |      0.7569 |
| TF-IDF znakowy     | LogisticRegression |       0.7567 |      0.7541 |     0.7647 |    0.7634 |       0.7665 |      0.7644 |
| TF-IDF znakowy     | LinearSVC          |       0.7618 |      0.7595 |     0.7618 |    0.7595 |       0.7647 |      0.7628 |
| TF-IDF znakowy     | RidgeClassifier    |       0.7632 |      0.7608 |     0.7623 |    0.7616 |       0.7647 |      0.7623 |
| TF-IDF znakowy     | KNN                |       0.7478 |      0.7491 |     0.7276 |    0.7316 |       0.7478 |      0.7491 |
| TF-IDF znakowy     | Perceptron         |       0.7192 |      0.7160 |     0.7182 |    0.7203 |       0.7234 |      0.7308 |
| TF-IDF znakowy     | SGDClassifier      |       0.7595 |      0.7572 |     0.7562 |    0.7536 |       0.7562 |      0.7538 |
| Word2Vec + średnia | Naive Bayes        |       0.6882 |      0.6657 |     0.6882 |    0.6657 |       0.6882 |      0.6657 |
| Word2Vec + średnia | LogisticRegression |       0.7103 |      0.7035 |     0.7084 |    0.7004 |       0.7107 |      0.7038 |
| Word2Vec + średnia | LinearSVC          |       0.7046 |      0.6971 |     0.7126 |    0.7023 |       0.7150 |      0.7051 |
| Word2Vec + średnia | RidgeClassifier    |       0.7098 |      0.7017 |     0.7135 |    0.7055 |       0.7098 |      0.7017 |
| Word2Vec + średnia | KNN                |       0.6845 |      0.6809 |     0.6845 |    0.6809 |       0.6821 |      0.6744 |
| Word2Vec + średnia | Perceptron         |       0.6076 |      0.6009 |     0.6273 |    0.6124 |       0.6076 |      0.6009 |
| Word2Vec + średnia | SGDClassifier      |       0.7121 |      0.7028 |     0.7032 |    0.6955 |       0.7075 |      0.7009 |
| Doc2Vec            | Naive Bayes        |       0.7079 |      0.6896 |     0.7079 |    0.6896 |       0.7079 |      0.6896 |
| Doc2Vec            | LogisticRegression |       0.7229 |      0.7132 |     0.7182 |    0.7078 |       0.7178 |      0.7072 |
| Doc2Vec            | LinearSVC          |       0.7168 |      0.7057 |     0.7159 |    0.7044 |       0.7178 |      0.7061 |
| Doc2Vec            | RidgeClassifier    |       0.7178 |      0.7055 |     0.7182 |    0.7067 |       0.7173 |      0.7057 |
| Doc2Vec            | KNN                |       0.7046 |      0.6939 |     0.7192 |    0.7105 |       0.7065 |      0.6946 |
| Doc2Vec            | Perceptron         |       0.6203 |      0.6072 |     0.6385 |    0.6399 |       0.6634 |      0.6410 |
| Doc2Vec            | SGDClassifier      |       0.7154 |      0.7052 |     0.7196 |    0.7111 |       0.7206 |      0.7110 |
| GloVe + średnia    | Naive Bayes        |       0.6939 |      0.6936 |     0.6939 |    0.6936 |       0.6939 |      0.6936 |
| GloVe + średnia    | LogisticRegression |       0.7290 |      0.7289 |     0.7346 |    0.7338 |       0.7342 |      0.7339 |
| GloVe + średnia    | LinearSVC          |       0.7300 |      0.7301 |     0.7295 |    0.7295 |       0.7295 |      0.7295 |
| GloVe + średnia    | RidgeClassifier    |       0.7304 |      0.7294 |     0.7295 |    0.7287 |       0.7309 |      0.7298 |
| GloVe + średnia    | KNN                |       0.7154 |      0.7080 |     0.7173 |    0.7094 |       0.7182 |      0.7120 |
| GloVe + średnia    | Perceptron         |       0.6315 |      0.5990 |     0.6306 |    0.6408 |       0.6071 |      0.6259 |
| GloVe + średnia    | SGDClassifier      |       0.7243 |      0.7239 |     0.7318 |    0.7330 |       0.7304 |      0.7299 |

</details>

### Porównanie metod strojenia

|               |   sredni_cv_f1 |   sredni_test_f1 |     proby |   czas_obliczen_min |   czas_zegarowy_min |   najlepsza_w_parach |
|:--------------|---------------:|-----------------:|----------:|--------------------:|--------------------:|---------------------:|
| random search |         0.7100 |           0.7187 |  840.0000 |             91.7646 |             27.9810 |              12.0000 |
| grid search   |         0.7097 |           0.7209 |  684.0000 |             87.7447 |             24.8775 |               2.0000 |
| Optuna (TPE)  |         0.7114 |           0.7208 | 1260.0000 |            107.7628 |             55.1811 |              28.0000 |

![Metody strojenia](figures/tuning_methods.png)

### Macierze pomyłek

18 plików PNG w [figures/confusion_matrices/](figures/confusion_matrices/) — po jednym na metodę strojenia
i reprezentację, każdy z 7 macierzami (wszystkie klasyfikatory). Przykład (TF-IDF słowny, Optuna):

![Macierze pomyłek](figures/confusion_matrices/cm_optuna_tfidf_slowny.png)

### Wnioski w skrócie

- Reprezentacje rzadkie (TF-IDF słowny 0,756, znakowy 0,754, BoW 0,735 — średnie F1) wyraźnie wygrywają z gęstymi
  (GloVe 0,708, Doc2Vec 0,694, Word2Vec 0,678); embeddingi uczone na 8,5 tys. krótkich zdań są słabe, gotowe GloVe
  pomagają, ale uśrednianie traci kolejność słów.
- Klasyfikatory liniowe z regularyzacją (LogisticRegression, Ridge, SGD, LinearSVC) są najlepsze i praktycznie
  równorzędne; ComplementNB jest równie dobry na reprezentacjach rzadkich; KNN i Perceptron najsłabsze.
- Metody strojenia dają niemal ten sam wynik testowy (różnice < 0,3 pkt proc. średnio, poniżej błędu pomiaru
  ≈ 0,9 pkt proc.); Optuna najczęściej znajduje najlepsze CV-F1, kosztem największej liczby prób.

Szczegółowa analiza: [report/sprawozdanie.pdf](report/sprawozdanie.pdf), rozdział 6.


## Struktura

```
src/        kod (data, representations, classifiers, tuning, features, run_experiments, make_figures, build_report)
results/    results_all.csv/json (126 przebiegów z parametrami i macierzami), tabele .md
figures/    confusion_matrices/cm_<metoda>_<reprezentacja>.png (18 plików × 7 macierzy), wykresy zbiorcze
report/     sprawozdanie.pdf, wnioski.md
```
