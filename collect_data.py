"""Record your OWN signs with the webcam, using the same segmentation as the live app.

Use it to test on a signer the model never saw (the real test of generalization):

    python collect_data.py --list
    python collect_data.py --signer carl --signs "HELLO" "THANK YOU" --count 10
    python evaluate.py --own

Just sign when ready: recording starts when your hand appears and stops when it leaves.
Keys: u = undo last clip | s = next sign | q = quit
"""
import argparse
import time
import cv2
import numpy as np
from config import *
from dataset import load_labels, safe
from landmarks import HandExtractor
from segmenter import SignSegmenter


def put(frame, s, y, color=(255, 255, 255), scale=0.8):
    cv2.putText(frame, s, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(frame, s, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", default="me")
    ap.add_argument("--signs", nargs="*")
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    labels = load_labels()
    if args.list:
        print("\n".join(labels))
        return
    signs = args.signs or labels
    unknown = [s for s in signs if s not in labels]
    if unknown:
        raise SystemExit(f"Unknown signs: {unknown}. Use --list to see valid names.")
    assert "__" not in args.signer

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ext = HandExtractor()
    quit_all = False

    for sign in signs:
        if quit_all:
            break
        folder = OWN_DIR / safe(sign)
        folder.mkdir(parents=True, exist_ok=True)
        n = len(list(folder.glob(f"{args.signer}__*.npy")))
        seg = SignSegmenter()
        last_file, msg = None, ""
        while n < args.count:
            ok, frame = cap.read()
            if not ok:
                quit_all = True
                break
            frame = cv2.flip(frame, 1)
            now = time.perf_counter()
            feats, found, res = ext.process(frame)
            done, seq = seg.update(now, feats, found)
            if done:
                if seq is None:
                    msg = "too short - try again"
                else:
                    last_file = folder / f"{args.signer}__{int(time.time() * 1000)}.npy"
                    np.save(last_file, seq)
                    n += 1
                    msg = "saved"
            ext.draw(frame, res)
            put(frame, f"{sign}  ({n}/{args.count})", 35, (0, 255, 255))
            put(frame, "RECORDING..." if seg.active else "ready - sign when you like", 70,
                (0, 0, 255) if seg.active else (0, 255, 0))
            put(frame, msg, 105, scale=0.6)
            put(frame, "u undo | s next sign | q quit", frame.shape[0] - 15, scale=0.5)
            cv2.imshow("collect", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                quit_all = True
            elif k == ord("s"):
                break
            elif k == ord("u") and last_file is not None and last_file.exists():
                last_file.unlink()
                n -= 1
                last_file, msg = None, "last clip deleted"
            if quit_all:
                break

    cap.release()
    ext.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
