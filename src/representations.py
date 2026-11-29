"""Sześć reprezentacji tekstu (3 rzadkie, 2 gęste uczone na korpusie, 1 gotowa).

Każda reprezentacja to obiekt z metodami fit(docs) i transform(docs), gdzie docs
to listy tokenów po preprocessingu. fit() widzi wyłącznie dane uczące (fałd CV
albo cały zbiór uczący) — słownik, IDF, Word2Vec i Doc2Vec nie widzą danych
walidacyjnych ani testowych. Reprezentacje gęste są standaryzowane
(StandardScaler dopasowany na danych uczących), bo SVC, KNN i regresja
logistyczna są wrażliwe na skalę cech.
"""
import numpy as np
from gensim.models import Word2Vec
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from config import SEED


def _join(docs):
    return [" ".join(d) for d in docs]


class SparseVec:
    kind = "sparse"

    def __init__(self, vectorizer):
        self.vec = vectorizer

    def fit(self, docs):
        self.vec.fit(_join(docs))
        return self

    def transform(self, docs):
        return self.vec.transform(_join(docs)).astype(np.float64).tocsr()


class DenseBase:
    kind = "dense"

    def fit(self, docs):
        self._fit(docs)
        self.scaler = StandardScaler().fit(self._embed(docs))
        return self

    def transform(self, docs):
        return self.scaler.transform(self._embed(docs))


def _mean_vectors(docs, kv, dim):
    out = np.zeros((len(docs), dim), dtype=np.float64)
    for i, d in enumerate(docs):
        vecs = [kv[w] for w in d if w in kv]
        if vecs:                    # dokument bez znanych słów -> wektor zerowy
            out[i] = np.mean(vecs, axis=0)
    return out


class Word2VecMean(DenseBase):
    """Word2Vec (skip-gram) uczony na zbiorze uczącym + średnia wektorów słów."""

    def __init__(self, vector_size=100, window=5, min_count=2, sg=1, epochs=30):
        self.params = dict(vector_size=vector_size, window=window, min_count=min_count,
                           sg=sg, epochs=epochs)

    def _fit(self, docs):
        self.model = Word2Vec(sentences=docs, seed=SEED, workers=1, **self.params)

    def _embed(self, docs):
        return _mean_vectors(docs, self.model.wv, self.params["vector_size"])


class Doc2VecRep(DenseBase):
    """Doc2Vec PV-DBOW (dm=0) z jednoczesnym uczeniem wektorów słów (dbow_words=1).

    Wektory dokumentów — również uczących — wyznaczane są przez infer_vector,
    żeby rozkład cech na zbiorze uczącym i testowym był taki sam.
    """

    def __init__(self, vector_size=100, window=5, min_count=2, epochs=40, dm=0):
        self.params = dict(vector_size=vector_size, window=window, min_count=min_count,
                           epochs=epochs, dm=dm, dbow_words=1)

    def _fit(self, docs):
        tagged = [TaggedDocument(d, [i]) for i, d in enumerate(docs)]
        self.model = Doc2Vec(tagged, seed=SEED, workers=1, **self.params)

    def _embed(self, docs):
        self.model.random.seed(SEED)    # deterministyczna inferencja
        return np.vstack([self.model.infer_vector(d, epochs=self.params["epochs"]) for d in docs])


class PretrainedMean(DenseBase):
    """Gotowe wektory (GloVe Wikipedia+Gigaword, 100 wymiarów) + średnia."""

    _cache = {}

    def __init__(self, name="glove-wiki-gigaword-100"):
        self.name = name

    def _fit(self, docs):
        if self.name not in self._cache:
            import gensim.downloader as api
            self._cache[self.name] = api.load(self.name)
        self.kv = self._cache[self.name]

    def _embed(self, docs):
        return _mean_vectors(docs, self.kv, self.kv.vector_size)


# nazwa -> (fabryka, opis parametrów do README/sprawozdania)
REPRESENTATIONS = {
    "BoW": (lambda: SparseVec(CountVectorizer(min_df=2)),
            "CountVectorizer(min_df=2)"),
    "TF-IDF słowny": (lambda: SparseVec(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                      "TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)"),
    "TF-IDF znakowy": (lambda: SparseVec(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                                         min_df=2, sublinear_tf=True)),
                       "TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=2, sublinear_tf=True)"),
    "Word2Vec + średnia": (lambda: Word2VecMean(),
                           "Word2Vec(vector_size=100, window=5, min_count=2, sg=1, epochs=30) "
                           "+ średnia wektorów słów + StandardScaler"),
    "Doc2Vec": (lambda: Doc2VecRep(),
                "Doc2Vec(dm=0, dbow_words=1, vector_size=100, window=5, min_count=2, epochs=40), "
                "infer_vector + StandardScaler"),
    "GloVe + średnia": (lambda: PretrainedMean("glove-wiki-gigaword-100"),
                        "gensim.downloader 'glove-wiki-gigaword-100' + średnia wektorów słów + StandardScaler"),
}
