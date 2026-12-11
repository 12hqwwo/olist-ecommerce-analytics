import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer

NEGATIONS = {"não", "nem", "sem"}
SPELLINGS = {"nao": "não", "ñ": "não"}
NON_LETTERS = re.compile(r"[^a-záàâãéêíóôõúçñ]+")


def portuguese_normalizer():
    nltk.download("stopwords", quiet=True)
    nltk.download("rslp", quiet=True)

    ignored = set(stopwords.words("portuguese")) - NEGATIONS
    stemmer = RSLPStemmer()

    def normalize(text):
        words = NON_LETTERS.sub(" ", str(text).lower()).split()

        words = [SPELLINGS.get(word, word) for word in words]

        return " ".join(
            stemmer.stem(word) for word in words if word not in ignored
        )

    return normalize
