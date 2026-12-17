"""Joblib-based persistence for trained model components."""
from pathlib import Path
import joblib


class FileStorage:
    def __init__(self, model_dir: str | Path = "models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def save(self, obj, filename: str) -> Path:
        destination = self.model_dir / filename
        joblib.dump(obj, destination)
        return destination

    def load(self, filename: str):
        source = self.model_dir / filename
        if not source.exists():
            raise FileNotFoundError(
                f"Model artifact not found: {source}. Train the model first."
            )
        return joblib.load(source)
