"""Inference workflow for a single email message."""
from __future__ import annotations

from pathlib import Path

from src.adapters.persistence.file_storage import FileStorage


class PredictEmail:
    def __init__(self, model_dir: str | Path = "models"):
        storage = FileStorage(model_dir)
        self.preprocessor = storage.load("preprocessor.joblib")
        self.extractor = storage.load("tfidf_extractor.joblib")
        self.classifier = storage.load("sklearn_model.joblib")

    def execute(self, email_text: str) -> dict:
        cleaned = self.preprocessor.clean(email_text)
        features = self.extractor.transform([cleaned])
        probabilities = self.classifier.predict_proba(features)[0]
        best_index = int(probabilities.argmax())
        return {
            "label": str(self.classifier.classes_[best_index]),
            "confidence": round(float(probabilities[best_index]) * 100, 1),
            "probabilities": [
                {"label": str(label), "score": round(float(score) * 100, 1)}
                for label, score in zip(self.classifier.classes_, probabilities)
            ],
        }
