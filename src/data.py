"""Wczytanie zbioru Sentence Polarity v1.0 (Pang i Lee, 2005) i preprocessing.

Preprocessing: lowercase -> usunięcie interpunkcji/liczb -> usunięcie stopwords
-> lematyzacja WordNet z tagami części mowy.

Uwaga dot. stopwords: lista NLTK zawiera negacje (not, no, nor, don't, isn't ...).
W analizie sentymentu niosą one kluczową informację ("not funny" vs "funny"),
więc formy z "n't" sprowadzamy do "not" i zachowujemy negacje — pozostałe
stopwords są usuwane.
"""
import pickle
import re

import nltk
from nltk.corpus import sentence_polarity, stopwords, wordnet
from nltk.stem import WordNetLemmatizer

from config import CACHE

NLTK_PACKAGES = ["sentence_polarity", "stopwords", "wordnet", "omw-1.4",
                 "averaged_perceptron_tagger_eng"]
NEGATIONS = {"not", "no", "nor", "never"}
TOKEN_RE = re.compile(r"^[a-z][a-z'\-]*$")


def ensure_nltk() -> None:
    for pkg in NLTK_PACKAGES:
        nltk.download(pkg, quiet=True)


def _wn_pos(tag: str) -> str:
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)


def build_stopwords() -> set[str]:
    sw = set(stopwords.words("english"))
    return {w for w in sw if w not in NEGATIONS and not w.endswith("n't")}


def preprocess(tokens: list[str], sw: set[str], lemm: WordNetLemmatizer) -> list[str]:
    toks = []
    for t in tokens:
        t = t.lower()
        if t.endswith("n't") or t in NEGATIONS or t == "cannot":  # doesn't, won't, cannot -> not
            toks.append("not")
            continue
        if t.endswith("'s"):                    # dopełniacz: jackson's -> jackson
            t = t[:-2]
        if TOKEN_RE.match(t):
            toks.append(t.strip("'-"))
    tagged = nltk.pos_tag(toks)                    # tagowanie przed usunięciem stopwords (kontekst)
    out = []
    for word, tag in tagged:
        if not word or word in sw:
            continue
        out.append(lemm.lemmatize(word, _wn_pos(tag)))
    return out


def load_dataset(use_cache: bool = True):
    """Zwraca (raw_texts, tokens, labels); pozytywny = 1, negatywny = 0."""
    path = CACHE / "dataset.pkl"
    if use_cache and path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    ensure_nltk()
    sw, lemm = build_stopwords(), WordNetLemmatizer()
    raw, tokens, labels = [], [], []
    for label, cat in ((0, "neg"), (1, "pos")):
        for sent in sentence_polarity.sents(categories=cat):
            raw.append(" ".join(sent))
            tokens.append(preprocess(sent, sw, lemm))
            labels.append(label)
    data = (raw, tokens, labels)
    CACHE.mkdir(exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f)
    return data


if __name__ == "__main__":
    import numpy as np
    raw, tokens, y = load_dataset(use_cache=False)
    lens = np.array([len(t) for t in tokens])
    print(f"zdań: {len(raw)}, pozytywnych: {sum(y)}, pustych po preprocessingu: {(lens == 0).sum()}")
    print(f"średnia liczba tokenów: przed {np.mean([len(r.split()) for r in raw]):.1f}, po {lens.mean():.1f}")
    for i in (0, 1, 5331, 5332):
        print(raw[i], "\n  ->", tokens[i])
