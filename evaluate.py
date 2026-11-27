"""Evaluate trained models.

    python evaluate.py              # FSL-105 test split
    python evaluate.py --own        # clips you recorded yourself (a signer the model never saw)
"""
import argparse
import time
from config import *
from dataset import load_all, load_own, split
from metrics import report
from predictors import load_predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lstm", "baseline", "both"], default="both")
    ap.add_argument("--own", action="store_true")
    args = ap.parse_args()

    X, y, sp, labels = load_all()
    if args.own:
        Xte, yte = load_own(labels)
        tag = "own recordings"
    else:
        _, _, (Xte, yte) = split(X, y, sp)
        tag = "FSL-105 test split"
    if len(Xte) == 0:
        raise SystemExit("No test clips found.")

    for kind in (["baseline", "lstm"] if args.model == "both" else [args.model]):
        p = load_predictor(kind)
        assert p.labels == labels, "model was trained on a different sign list; retrain"
        probs = p.predict_proba(Xte)
        report(probs, yte, labels, f"{kind.upper()} on {tag}",
               MODEL_DIR / f"{kind}_{'own' if args.own else 'test'}_per_sign.csv")
        n = min(100, len(Xte))
        t0 = time.perf_counter()
        for i in range(n):
            p.predict_proba(Xte[i:i + 1])
        print(f"mean inference time: {(time.perf_counter() - t0) / n * 1000:.1f} ms per sign")


if __name__ == "__main__":
    main()
