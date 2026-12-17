"""Small interfaces that keep the application components loosely coupled."""
from abc import ABC, abstractmethod
from typing import Any


class IPreprocessor(ABC):
    @abstractmethod
    def clean(self, text: str) -> str:
        """Normalize a text input."""


class IFeatureExtractor(ABC):
    @abstractmethod
    def fit_transform(self, texts: list[str]) -> Any:
        """Fit the feature extractor and transform training text."""

    @abstractmethod
    def transform(self, texts: list[str]) -> Any:
        """Transform new text using the fitted extractor."""


class IClassifier(ABC):
    @abstractmethod
    def fit(self, features: Any, labels: list[str]) -> None:
        """Fit the classifier."""

    @abstractmethod
    def predict(self, features: Any) -> list[str]:
        """Predict a label for each feature row."""
