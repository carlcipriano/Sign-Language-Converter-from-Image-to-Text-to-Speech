"""Top-1 / top-5 accuracy, macro-F1, per-class scores and common confusions."""
import csv
from collections import Counter
import numpy as np
from sklearn.metrics import f1_score


def topk_accuracy(probs, y, k=5):
    k = min(k, probs.shape[1])
    top = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean((top == y[:, None]).any(axis=1)))


def report(probs, y, labels, name="", csv_path=None):
    pred = probs.argmax(1)
    present = np.unique(y)
    f1 = f1_score(y, pred, labels=present, average="macro", zero_division=0)
    top1, top5 = float(np.mean(pred == y)), topk_accuracy(probs, y, 5)
    print(f"\n===== {name} =====")
    print(f"clips: {len(y)} | signs: {len(present)}")
    print(f"top-1 accuracy: {top1:.3f} | top-5 accuracy: {top5:.3f} | macro-F1: {f1:.3f}")

    per = f1_score(y, pred, labels=present, average=None, zero_division=0)
    order = np.argsort(per)
    print("weakest signs:", ", ".join(f"{labels[present[i]]} ({per[i]:.2f})" for i in order[:5]))
    conf = Counter((labels[t], labels[p]) for t, p in zip(y, pred) if t != p)
    if conf:
        print("most common mix-ups:")
        for (t, p), n in conf.most_common(8):
            print(f"  {t} -> {p}: {n}")
    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sign", "clips", "f1"])
            for i, c in enumerate(present):
                w.writerow([labels[c], int((y == c).sum()), f"{per[i]:.3f}"])
        print(f"per-sign scores saved to {csv_path}")
    return {"top1": top1, "top5": top5, "macro_f1": float(f1)}
