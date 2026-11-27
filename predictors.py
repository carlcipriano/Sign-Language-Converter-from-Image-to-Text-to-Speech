"""Common interface so the app and evaluation can use either model."""
import json
import joblib
import numpy as np
from config import MODEL_DIR
from dataset import summary_features


class FullWidth:
    """Wraps a sklearn classifier so predict_proba always has one column per sign,
    even if a sign had no training clip."""

    def __init__(self, clf, n_classes):
        self.clf, self.n = clf, n_classes

    def predict_proba(self, F):
        p = np.zeros((len(F), self.n))
        p[:, self.clf.classes_] = self.clf.predict_proba(F)
        return p


class BaselinePredictor:
    name = "baseline"

    def __init__(self):
        b = joblib.load(MODEL_DIR / "baseline.joblib")
        self.model, self.labels = b["model"], b["labels"]

    def predict_proba(self, X):
        return self.model.predict_proba(summary_features(np.asarray(X, np.float32)))


class LSTMPredictor:
    name = "lstm"

    def __init__(self):
        import tensorflow as tf
        self.model = tf.keras.models.load_model(MODEL_DIR / "lstm.keras")
        self.labels = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
        self.predict_proba(np.zeros((1, *self.model.input_shape[1:]), np.float32))  # warm-up

    def predict_proba(self, X):
        return self.model(np.asarray(X, np.float32), training=False).numpy()


def load_predictor(kind):
    return LSTMPredictor() if kind == "lstm" else BaselinePredictor()
