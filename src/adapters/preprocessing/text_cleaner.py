"""NLTK-based email text preprocessing."""
from __future__ import annotations

import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from src.core.interfaces import IPreprocessor

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")


def ensure_nltk_resources() -> None:
    """Download the small NLTK resources needed by this preprocessor if missing."""
    resources = (
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    )
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)


class NLTKPreprocessor(IPreprocessor):
    """Lowercase, tokenize, and remove English stopwords and punctuation."""

    def __init__(self) -> None:
        ensure_nltk_resources()
        self.stop_words = set(stopwords.words("english"))
        self.punctuation = set(string.punctuation)

    def clean(self, text: str) -> str:
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        text = text.lower()
        text = _URL_PATTERN.sub(" urltoken ", text)
        text = _EMAIL_PATTERN.sub(" emailtoken ", text)
        tokens = word_tokenize(text)
        cleaned_tokens = [
            token for token in tokens
            if token not in self.stop_words
            and token not in self.punctuation
            and any(character.isalnum() for character in token)
        ]
        return " ".join(cleaned_tokens)
