"""Scikit-learn Logistic Regression classifier adapter."""
from sklearn.linear_model import LogisticRegression

from src.core.interfaces import IClassifier


class SklearnEmailClassifier(IClassifier):
    def __init__(self, max_iter: int = 1000):
        self.model = LogisticRegression(
            max_iter=max_iter,
            class_weight="balanced",
            random_state=42,
        )

    def fit(self, features, labels):
        self.model.fit(features, labels)

    def predict(self, features):
        return self.model.predict(features).tolist()

    def predict_proba(self, features):
        return self.model.predict_proba(features)

    @property
    def classes_(self):
        return self.model.classes_
