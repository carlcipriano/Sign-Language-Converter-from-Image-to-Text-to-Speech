"""Baseline: Random Forest or SVM on summary features (reference point for the LSTM)."""
import argparse
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from config import *
from dataset import load_all, split, summary_features
from metrics import report
from predictors import FullWidth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["rf", "svm"], default="svm")
    args = ap.parse_args()

    X, y, sp, labels = load_all()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split(X, y, sp)
    print(f"{len(labels)} signs | train {len(Xtr)} | val {len(Xva)} | test {len(Xte)}")

    if args.model == "rf":
        clf = RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1)
    else:
        clf = make_pipeline(StandardScaler(),
                            SVC(C=10, kernel="rbf", probability=True, random_state=SEED))
    clf.fit(summary_features(Xtr), ytr)
    model = FullWidth(clf, len(labels))

    report(model.predict_proba(summary_features(Xva)), yva, labels, "BASELINE validation")
    if len(Xte):
        report(model.predict_proba(summary_features(Xte)), yte, labels, "BASELINE test",
               MODEL_DIR / "baseline_per_sign.csv")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "labels": labels}, MODEL_DIR / "baseline.joblib")
    print("saved models/baseline.joblib")


if __name__ == "__main__":
    main()
