"""Turn the FSL-105 videos into landmark sequences (run once).

1. Download FSL-105 (CC BY 4.0): https://data.mendeley.com/datasets/48y2y99mb9/2
2. Unzip it anywhere, then:
       python prepare_fsl105.py --root path/to/FSL-105
       python prepare_fsl105.py --root path/to/FSL-105 --categories GREETING FAMILY
       python prepare_fsl105.py --root path/to/FSL-105 --labels "HELLO" "THANK YOU"

It looks for train.csv / test.csv (columns: vid_path, label, category). If there are
none, it uses the parent folder of each video as the label and makes its own split.
Extracted clips are cached in data/cache_*, so an interrupted run can resume.
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PureWindowsPath
import cv2
import numpy as np
from config import *
from landmarks import HandExtractor
from segmenter import finalize, resample


def extract_video(job):
    path, cache_path = job
    if cache_path.exists():
        d = np.load(cache_path)
        return d["seq"], bool(d["fallback"])
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1:
        fps = 30.0
    ext = HandExtractor()                       # fresh tracker per clip
    ts, fs, fl = [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if FLIP_DATASET_VIDEOS:
            frame = cv2.flip(frame, 1)
        f, found, _ = ext.process(frame)
        ts.append(len(ts) / fps)
        fs.append(f)
        fl.append(found)
    cap.release()
    ext.close()
    if len(ts) < 2:
        return None, False
    seq = finalize(ts, fs, fl)
    fallback = seq is None
    if fallback:                                # no usable hand span: use the whole clip
        seq = resample(ts, fs, ts[0], ts[-1])
    np.savez(cache_path, seq=seq, fallback=fallback)
    return seq, fallback


def build_index(root):
    vids = [p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXTS]
    index = {}
    for p in vids:
        rel = [x.lower() for x in p.relative_to(root).parts]
        for k in range(1, min(len(rel), 3) + 1):
            index.setdefault("/".join(rel[-k:]), []).append(p)
    return vids, index


def resolve(vid_path, index):
    parts = [x.lower() for x in PureWindowsPath(vid_path).parts]
    for k in range(min(len(parts), 3), 0, -1):
        c = index.get("/".join(parts[-k:]))
        if c and len(c) == 1:
            return c[0]
    return None


def read_csv(path, index):
    items = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames or []
        if "vid_path" not in cols or "label" not in cols:
            raise SystemExit(f"{path.name}: expected columns vid_path,label[,category]; found {cols}")
        for row in rd:
            p = resolve(row["vid_path"], index)
            if p is None:
                print(f"  not found: {row['vid_path']}")
                continue
            items.append((p, row["label"].strip(), (row.get("category") or "").strip()))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path, help="folder with the unzipped dataset")
    ap.add_argument("--labels", nargs="*", help="keep only these signs")
    ap.add_argument("--categories", nargs="*", help="keep only these categories, e.g. GREETING")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    vids, index = build_index(args.root)
    if not vids:
        raise SystemExit(f"No videos found under {args.root}")
    print(f"found {len(vids)} videos")

    csvs = {p.stem.lower(): p for p in args.root.rglob("*.csv")}
    train_csv = next((p for k, p in csvs.items() if "train" in k), None)
    test_csv = next((p for k, p in csvs.items() if "test" in k), None)

    items = []                                   # (path, label, category, split 0/1)
    if train_csv and test_csv:
        print(f"using {train_csv.name} and {test_csv.name}")
        items += [(*i, 0) for i in read_csv(train_csv, index)]
        items += [(*i, 1) for i in read_csv(test_csv, index)]
    else:
        print("no train/test CSV found: using folder names as labels, 80/20 random split")
        rng = np.random.default_rng(SEED)
        by_label = {}
        for p in vids:
            by_label.setdefault(p.parent.name, []).append(p)
        for lab, ps in by_label.items():
            ps = sorted(ps)
            rng.shuffle(ps)
            cut = max(1, int(round(len(ps) * 0.2)))
            items += [(p, lab, "", 1 if i < cut else 0) for i, p in enumerate(ps)]

    if args.labels:
        keep = {s.lower() for s in args.labels}
        items = [i for i in items if i[1].lower() in keep]
    if args.categories:
        keep = {s.lower() for s in args.categories}
        items = [i for i in items if i[2].lower() in keep]
    if not items:
        raise SystemExit("No clips left after filtering.")

    labels = sorted({i[1] for i in items})
    lab_idx = {l: k for k, l in enumerate(labels)}
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"cache_pos{int(USE_POSITION)}_flip{int(FLIP_DATASET_VIDEOS)}_len{SEQ_LEN}"
    cache.mkdir(exist_ok=True)
    jobs = [(p, cache / (str(p.relative_to(args.root)).replace(os.sep, "__") + ".npz"))
            for p, *_ in items]

    print(f"extracting landmarks from {len(jobs)} clips with {args.workers} workers ...")
    X, y, split, kept_paths, fallbacks = [], [], [], [], 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for n, (res, it) in enumerate(zip(ex.map(extract_video, jobs, chunksize=4), items), 1):
            seq, fb = res
            if seq is not None:
                X.append(seq)
                y.append(lab_idx[it[1]])
                split.append(it[3])
                kept_paths.append(str(it[0].relative_to(args.root)))
                fallbacks += fb
            if n % 100 == 0:
                print(f"  {n}/{len(jobs)}")

    np.savez_compressed(FEATURES_FILE, X=np.stack(X).astype(np.float32), y=np.array(y),
                        split=np.array(split), labels=np.array(labels), paths=np.array(kept_paths))
    split = np.array(split)
    print(f"\nsaved {FEATURES_FILE}")
    print(f"{len(labels)} signs | train clips {(split == 0).sum()} | test clips {(split == 1).sum()}")
    print(f"clips where hand trimming failed (whole clip used): {fallbacks}/{len(X)}")
    if fallbacks > 0.3 * len(X):
        print("WARNING: many clips had no usable hand span. Try opening a few videos to check "
              "that hands are visible, and lower MIN_HAND_FRAMES in config.py.")


if __name__ == "__main__":
    main()
