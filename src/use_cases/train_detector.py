"""Training workflow for the email phishing detector."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.adapters.classification.sklearn_model import SklearnEmailClassifier
from src.adapters.feature_extraction.tfidf_extractor import TFIDFExtractor
from src.adapters.persistence.file_storage import FileStorage
from src.adapters.preprocessing.text_cleaner import NLTKPreprocessor


def train_detector(
    dataset_path: str | Path = "data/emails.csv",
    test_size: float = 0.2,
    model_dir: str | Path = "models",
) -> dict:
    """Train, evaluate, and persist the preprocessing/TF-IDF/classifier components."""
    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}. See data/README.md for the CSV format."
        )
    if not 0.1 <= test_size <= 0.4:
        raise ValueError("test_size must be between 0.1 and 0.4.")

    data = pd.read_csv(dataset_path)
    if not {"text", "label"}.issubset(data.columns):
        raise ValueError("Dataset must contain 'text' and 'label' columns.")

    data = data[["text", "label"]].dropna()
    data["text"] = data["text"].astype(str).str.strip()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data = data[(data["text"] != "") & (data["label"] != "")]

    counts = data["label"].value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError("At least two classes are required, with at least two rows per class.")

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"].tolist(),
        data["label"].tolist(),
        test_size=test_size,
        random_state=42,
        stratify=data["label"],
    )

    preprocessor = NLTKPreprocessor()
    train_clean = [preprocessor.clean(text) for text in X_train]
    test_clean = [preprocessor.clean(text) for text in X_test]

    extractor = TFIDFExtractor()
    X_train_features = extractor.fit_transform(train_clean)
    X_test_features = extractor.transform(test_clean)

    classifier = SklearnEmailClassifier()
    classifier.fit(X_train_features, y_train)
    predictions = classifier.predict(X_test_features)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=classifier.classes_
        ).tolist(),
        "labels": [str(label) for label in classifier.classes_],
        "test_samples": len(y_test),
    }

    storage = FileStorage(model_dir)
    storage.save(preprocessor, "preprocessor.joblib")
    storage.save(extractor, "tfidf_extractor.joblib")
    storage.save(classifier, "sklearn_model.joblib")
    Path(model_dir, "evaluation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics
