"""TF-IDF feature extraction adapter."""
from sklearn.feature_extraction.text import TfidfVectorizer

from src.core.interfaces import IFeatureExtractor


class TFIDFExtractor(IFeatureExtractor):
    def __init__(self, max_features: int = 10_000, ngram_range: tuple[int, int] = (1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
        )

    def fit_transform(self, texts):
        return self.vectorizer.fit_transform(texts)

    def transform(self, texts):
        return self.vectorizer.transform(texts)
