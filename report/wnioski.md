## Reprezentacje

- **Reprezentacje rzadkie wyraźnie wygrywają z gęstymi.** Średnie F1 testowe (po 7 klasyfikatorach): TF-IDF słowny 0,756, TF-IDF znakowy 0,754, BoW 0,735, wobec GloVe + średnia 0,708, Doc2Vec 0,694 i Word2Vec + średnia 0,678. Każdy z klasyfikatorów liniowych osiąga na TF-IDF słownym o 3–4 pkt proc. więcej niż na najlepszej reprezentacji gęstej.
- **TF-IDF słowny (unigramy + bigramy) to najlepsza reprezentacja.** Bigramy zachowują krótkie konstrukcje typu „not funny”, „well made” — przy zachowanych negacjach ma to znaczenie dla sentymentu. Ważenie IDF z `sublinear_tf` poprawia wyniki względem surowych zliczeń BoW, szczególnie dla KNN (0,654 → 0,742), który na zliczeniach mierzy odległości zdominowane przez długość zdania.
- **TF-IDF znakowy jest praktycznie równie dobry jak słowny** (różnica 0,2 pkt proc., w granicach szumu) — n-gramy znakowe odporne są na odmiany i literówki, ale dają 45 tys. cech i najdłuższe uczenie.
- **Spośród gęstych najlepsze są gotowe wektory GloVe.** Word2Vec i Doc2Vec uczone od zera na ok. 8,5 tys. krótkich zdań (≈ 90 tys. tokenów po preprocessingu) nie mają dość danych, by nauczyć się dobrych wektorów; GloVe trenowany na Wikipedii i Gigaword daje +2–3 pkt proc. Wszystkie warianty uśredniania tracą jednak kolejność słów i rozmywają pojedyncze słowa nacechowane emocjonalnie w średniej, dlatego nie dorównują TF-IDF.

## Klasyfikatory

- **Najlepsze są modele liniowe z regularyzacją**: LogisticRegression (średnie F1 0,738), RidgeClassifier (0,736), SGDClassifier (0,736) i LinearSVC (0,735) — różnice między nimi są mniejsze niż błąd pomiaru. Przy wielu rzadkich cechach i małej liczbie przykładów granica liniowa z odpowiednio dobraną siłą regularyzacji jest wystarczająca.
- **Najlepsze pojedyncze połączenie: TF-IDF słowny + SGDClassifier** (grid search; accuracy 0,769, F1 0,771), tuż za nim TF-IDF słowny + LogisticRegression (Optuna; 0,767 / 0,767) i TF-IDF słowny + RidgeClassifier (0,768 / 0,766).
- **Naive Bayes** (ComplementNB) jest bardzo dobry na reprezentacjach rzadkich (F1 ok. 0,76, najwyższe CV-F1 ze wszystkich), a przy tym najszybszy; GaussianNB na gęstych wektorach jest słabszy, bo założenie niezależnych cech o rozkładzie normalnym nie pasuje do skorelowanych wymiarów embeddingów.
- **KNN** wypada średnio (0,705) — wymaga dobrej metryki (cosinus na TF-IDF działa, odległość na zliczeniach BoW nie). **Perceptron** jest najsłabszy (0,673): bez marginesu i z twardą regułą aktualizacji jest niestabilny, szczególnie na zaszumionych reprezentacjach gęstych.
- Macierze pomyłek są w większości symetryczne — błędy rozkładają się mniej więcej po równo między fałszywie pozytywne i fałszywie negatywne, co jest zgodne ze zrównoważonym zbiorem. Wyjątkiem jest KNN na BoW: 424 zdania pozytywne sklasyfikowane jako negatywne wobec 255 odwrotnych pomyłek — na surowych zliczeniach sąsiedztwo zdominowane jest przez krótkie, mało informatywne wektory. Ok. 23% zdań pozostaje błędnie klasyfikowanych — to prawdopodobnie w dużej mierze zdania ironiczne lub z mieszanym wydźwiękiem, których nie rozpoznaje model „worka słów”.

## Metody strojenia

- **Wszystkie trzy metody dają prawie identyczną jakość.** Średnie F1 testowe: random search 0,719, grid search 0,721, Optuna 0,721; różnice najlepszego CV-F1 w poszczególnych parach mieszczą się w ±1 pkt proc.
- **Optuna najczęściej znajduje najlepszy wynik CV** (28 z 42 par wobec 12 dla random search i 2 dla grid search), bo TPE zagęszcza próby wokół obiecujących wartości (np. C w regresji logistycznej) i miała najwięcej prób (30 wobec 20 i 8–24). Kosztuje to najwięcej obliczeń: 108 min sumarycznego czasu dopasowań wobec 92 min (random) i 88 min (grid).
- **Zysk na CV nie przenosi się w pełni na zbiór testowy.** Błąd standardowy accuracy przy 2 133 zdaniach testowych to ok. 0,9 pkt proc., czyli więcej niż różnice między metodami strojenia. Dla przestrzeni z 1–3 parametrami, w których jeden (siła regularyzacji) dominuje, rozsądnie zaprojektowana siatka lub 20 losowych prób wystarczają; Optuna zyskuje przewagę dopiero przy większych przestrzeniach i droższych modelach.
- Wykres zbieżności pokazuje, że random search i Optuna osiągają wynik bliski najlepszemu po kilku–kilkunastu próbach, podczas gdy grid search zależy od kolejności i gęstości siatki — gdy optimum leży między punktami siatki (np. Perceptron na GloVe), grid search zostaje wyraźnie w tyle.

## Podsumowanie

Dla krótkich zdań z recenzji najlepszym wyborem jest **TF-IDF słowny (1–2-gramy) z liniowym klasyfikatorem** (regresja logistyczna, SGD, Ridge, LinearSVC) — ok. 77% accuracy i F1. Wybór reprezentacji ma znacznie większy wpływ na wynik (do ~8 pkt proc.) niż wybór klasyfikatora liniowego (< 1 pkt proc.) czy metody strojenia (< 0,5 pkt proc. średnio). Gęste reprezentacje miałyby sens przy znacznie większym korpusie do uczenia albo przy modelach uwzględniających kolejność słów.
