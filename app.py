"""Real-time FSL recognition from a webcam.

    python app.py                    # LSTM + speech
    python app.py --model baseline --no-tts

How it works: raise your hand(s) -> the app records the sign -> when your hands leave the
frame (or after 4 s) it classifies the whole sign and shows the top-3 guesses.
Keys: q quit | c clear sentence | t toggle speech
"""
import argparse
import queue
import threading
import time
import cv2
import numpy as np
from config import *
from landmarks import HandExtractor
from predictors import load_predictor
from segmenter import SignSegmenter


class Speaker:
    """Offline TTS (pyttsx3) on its own thread so speech never blocks the video."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import pyttsx3
            engine = pyttsx3.init()
        except Exception as e:
            print(f"[TTS disabled] {e}")
            self.enabled = False
            return
        while True:
            engine.say(self.q.get())
            engine.runAndWait()

    def say(self, s):
        if self.enabled:
            self.q.put(s)


def put(frame, s, org, scale=0.8, color=(255, 255, 255), thick=2):
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3)
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lstm", "baseline"], default="lstm")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=CONF_THRESHOLD)
    ap.add_argument("--no-tts", action="store_true")
    args = ap.parse_args()

    predictor = load_predictor(args.model)
    labels = predictor.labels
    speaker = Speaker(not args.no_tts)
    ext = HandExtractor()
    seg = SignSegmenter()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    sentence, top3, status = [], [], ""
    accepted = False
    infer_ms, fps, last_t = 0.0, 0.0, time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6)
        last_t = now

        feats, found, res = ext.process(frame)
        ext.draw(frame, res)
        done, seq = seg.update(now, feats, found)

        if done:
            if seq is None:
                status, top3 = "Too short - try again", []
            else:
                t0 = time.perf_counter()
                probs = predictor.predict_proba(seq[None])[0]
                infer_ms = (time.perf_counter() - t0) * 1000
                order = np.argsort(-probs)[:3]
                top3 = [(labels[i], float(probs[i])) for i in order]
                accepted = top3[0][1] >= args.threshold
                if accepted:
                    status = top3[0][0]
                    sentence.append(top3[0][0])
                    speaker.say(top3[0][0].replace("_", " ").lower())
                else:
                    status = "Not sure - see guesses"

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 50), (30, 30, 30), -1)
        if seg.active:
            put(frame, f"RECORDING sign... {seg.elapsed(now):.1f}s", (12, 35), 0.9, (0, 0, 255))
        elif status:
            put(frame, status.upper(), (12, 35), 0.9,
                (0, 255, 120) if accepted and top3 else (0, 200, 255))
        else:
            put(frame, "Ready - raise your hands to sign", (12, 35), 0.8, (0, 255, 0))
        put(frame, f"{fps:3.0f} FPS", (w - 110, 35), 0.6)
        for i, (name, p) in enumerate(top3):
            put(frame, f"{i + 1}. {name}  {p:.0%}", (12, 85 + 30 * i), 0.65,
                (255, 255, 255) if i else (0, 255, 255))
        cv2.rectangle(frame, (0, h - 45), (w, h), (30, 30, 30), -1)
        put(frame, " | ".join(sentence[-4:]), (12, h - 15), 0.7, (255, 255, 0))
        put(frame, f"[{args.model}] {infer_ms:.0f} ms  q quit  c clear  t speech "
                   f"{'ON' if speaker.enabled else 'OFF'}", (12, h - 55), 0.5)

        cv2.imshow("FSL Recognition", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            sentence.clear()
            status, top3 = "", []
        if k == ord("t"):
            speaker.enabled = not speaker.enabled

    cap.release()
    ext.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
