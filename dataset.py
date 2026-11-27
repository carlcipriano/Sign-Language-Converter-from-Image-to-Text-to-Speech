"""Loading the prepared FSL-105 features and the optional own-webcam recordings."""
import numpy as np
from sklearn.model_selection import train_test_split
from config import *


def safe(label):
    return "".join("-" if c in '/\\:*?"<>|' else c for c in label).strip()


def load_all():
    if not FEATURES_FILE.exists():
        raise SystemExit("Run prepare_fsl105.py first.")
    d = np.load(FEATURES_FILE)
    return d["X"], d["y"], d["split"], [str(s) for s in d["labels"]]


def load_labels():
    return load_all()[3]


def split(X, y, sp):
    """train / val / test. Test = the dataset's own test split."""
    tr, te = sp == 0, sp == 1
    Xtr, ytr = X[tr], y[tr]
    try:
        Xt, Xv, yt, yv = train_test_split(Xtr, ytr, test_size=VAL_FRACTION,
                                          stratify=ytr, random_state=SEED)
    except ValueError:                       # a class has too few clips to stratify
        Xt, Xv, yt, yv = train_test_split(Xtr, ytr, test_size=VAL_FRACTION, random_state=SEED)
    return (Xt, yt), (Xv, yv), (X[te], y[te])


def load_own(labels):
    """Sequences you recorded with collect_data.py (a signer the model never saw)."""
    X, y = [], []
    for i, lab in enumerate(labels):
        for f in sorted((OWN_DIR / safe(lab)).glob("*.npy")):
            a = np.load(f)
            if a.shape == (SEQ_LEN, NUM_FEATURES):
                X.append(a)
                y.append(i)
    if not X:
        return np.zeros((0, SEQ_LEN, NUM_FEATURES), np.float32), np.zeros(0, int)
    return np.stack(X).astype(np.float32), np.array(y)


def summary_features(X):
    """Baseline features: mean, std, and the mean of each third of the sign."""
    thirds = np.array_split(np.arange(X.shape[1]), 3)
    parts = [X.mean(1), X.std(1)] + [X[:, t].mean(1) for t in thirds]
    return np.concatenate(parts, axis=1)
