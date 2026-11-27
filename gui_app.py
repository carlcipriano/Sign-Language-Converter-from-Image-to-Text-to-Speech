"""Tkinter GUI for real-time FSL recognition.

    python gui_app.py

Click "Start camera", raise your hands, sign, then lower your hands. The sign is
classified when your hands leave the frame (or after 4 s). Camera, MediaPipe and the
model run in a background thread so the window stays responsive.
(Linux: if tkinter is missing, install it with  sudo apt install python3-tk)
"""
import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from tkinter import font as tkfont
import cv2
import numpy as np
from PIL import Image, ImageTk
from app import Speaker
from config import *
from landmarks import HandExtractor
from predictors import load_predictor
from segmenter import SignSegmenter

VIDEO_W, VIDEO_H = 640, 480
GREEN, RED, ORANGE, GREY = "#1a9850", "#d73027", "#e08a00", "#666666"


def pretty(name):
    return name.replace("_", " ")


class Worker(threading.Thread):
    """Capture -> MediaPipe -> segmentation -> model. Talks to the GUI via a queue
    (events) and a 'latest frame' slot, never touching Tk objects directly."""

    def __init__(self, kind, camera, cache, threshold):
        super().__init__(daemon=True)
        self.kind, self.camera, self.cache = kind, camera, cache
        self.threshold = threshold
        self.stop_flag = threading.Event()
        self.events = queue.Queue()
        self.lock = threading.Lock()
        self.latest = None

    def stop(self):
        self.stop_flag.set()

    def run(self):
        cap = ext = None
        try:
            self.events.put(("loading", self.kind))
            if self.kind not in self.cache:
                try:
                    self.cache[self.kind] = load_predictor(self.kind)
                except Exception as e:
                    raise RuntimeError(
                        f"Could not load the {self.kind} model ({e}).\n"
                        "Train it first: python train_lstm.py / python train_baseline.py")
            predictor = self.cache[self.kind]
            labels = predictor.labels

            cap = cv2.VideoCapture(self.camera)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open camera {self.camera}.")
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_H)
            cap.set(cv2.CAP_PROP_FPS, 30)
            ext, seg = HandExtractor(), SignSegmenter()
            self.events.put(("ready",))

            fps, infer_ms, last = 0.0, 0.0, time.perf_counter()
            while not self.stop_flag.is_set():
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("The camera stopped sending frames.")
                frame = cv2.flip(frame, 1)
                now = time.perf_counter()
                fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
                last = now

                feats, found, res = ext.process(frame)
                ext.draw(frame, res)
                done, seq = seg.update(now, feats, found)
                if done:
                    if seq is None:
                        self.events.put(("short",))
                    else:
                        t0 = time.perf_counter()
                        probs = predictor.predict_proba(seq[None])[0]
                        infer_ms = (time.perf_counter() - t0) * 1000
                        order = np.argsort(-probs)[:3]
                        top3 = [(labels[i], float(probs[i])) for i in order]
                        self.events.put(("result", top3, top3[0][1] >= self.threshold))

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                with self.lock:
                    self.latest = (rgb, seg.active, seg.elapsed(now), found, fps, infer_ms)
        except Exception as e:
            self.events.put(("error", str(e)))
        finally:
            if cap is not None:
                cap.release()
            if ext is not None:
                ext.close()
            self.events.put(("stopped",))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Filipino Sign Language Recognition")
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        ttk.Style(self).theme_use("clam")

        self.speaker = Speaker(True)
        self.cache = {}                 # loaded predictors, kept between runs
        self.worker = None
        self.sentence = []
        self.was_active = False
        self.hold_until = 0.0
        self.f_big = tkfont.Font(size=26, weight="bold")
        self.f_mid = tkfont.Font(size=12)
        self.f_bold = tkfont.Font(size=11, weight="bold")

        self.build_ui()
        self.show_placeholder()
        self.after(15, self.refresh)

    # ------------------------------------------------------------------ layout
    def build_ui(self):
        root = ttk.Frame(self, padding=10)
        root.grid()

        # left: video
        left = ttk.Frame(root)
        left.grid(row=0, column=0, padx=(0, 12), sticky="n")
        self.blank = tk.PhotoImage(width=VIDEO_W, height=VIDEO_H)
        self.video = tk.Label(left, image=self.blank, compound="center", bg="#202020",
                              fg="#bbbbbb", font=self.f_mid)
        self.video.grid()
        self.hint = ttk.Label(left, text="Raise your hands to sign, then lower them.",
                              font=self.f_mid)
        self.hint.grid(pady=(6, 0))

        # right: controls and results
        right = ttk.Frame(root, width=360)
        right.grid(row=0, column=1, sticky="n")

        self.status_var = tk.StringVar(value="Camera off")
        self.status = tk.Label(right, textvariable=self.status_var, fg=GREY, font=self.f_bold,
                               anchor="w")
        self.status.grid(row=0, column=0, columnspan=2, sticky="we")

        ttk.Separator(right).grid(row=1, column=0, columnspan=2, sticky="we", pady=6)

        ttk.Label(right, text="Recognized sign", font=self.f_mid).grid(
            row=2, column=0, columnspan=2, sticky="w")
        self.result_var = tk.StringVar(value="-")
        self.result_lbl = tk.Label(right, textvariable=self.result_var, font=self.f_big,
                                   fg=GREY, anchor="w", wraplength=330, justify="left")
        self.result_lbl.grid(row=3, column=0, columnspan=2, sticky="we")
        self.conf_bar = ttk.Progressbar(right, maximum=100, length=330)
        self.conf_bar.grid(row=4, column=0, columnspan=2, sticky="we", pady=(2, 8))

        ttk.Label(right, text="Top 3 guesses", font=self.f_bold).grid(
            row=5, column=0, columnspan=2, sticky="w")
        self.top_rows = []
        for i in range(3):
            name = ttk.Label(right, text="", width=24)
            pct = ttk.Label(right, text="", width=5, anchor="e")
            bar = ttk.Progressbar(right, maximum=100, length=330)
            name.grid(row=6 + 2 * i, column=0, sticky="w")
            pct.grid(row=6 + 2 * i, column=1, sticky="e")
            bar.grid(row=7 + 2 * i, column=0, columnspan=2, sticky="we")
            self.top_rows.append((name, pct, bar))

        ttk.Separator(right).grid(row=12, column=0, columnspan=2, sticky="we", pady=8)

        ttk.Label(right, text="Sentence", font=self.f_bold).grid(
            row=13, column=0, columnspan=2, sticky="w")
        self.sentence_var = tk.StringVar(value="")
        tk.Label(right, textvariable=self.sentence_var, font=self.f_mid, wraplength=330,
                 justify="left", anchor="nw", height=3, bg="#f4f4f4", relief="sunken",
                 padx=6, pady=4).grid(row=14, column=0, columnspan=2, sticky="we")
        btns = ttk.Frame(right)
        btns.grid(row=15, column=0, columnspan=2, sticky="we", pady=4)
        ttk.Button(btns, text="Clear", command=self.clear).pack(side="left")
        ttk.Button(btns, text="Copy", command=self.copy).pack(side="left", padx=4)
        ttk.Button(btns, text="Speak", command=self.speak_all).pack(side="left")

        ttk.Separator(right).grid(row=16, column=0, columnspan=2, sticky="we", pady=8)

        # settings
        ttk.Label(right, text="Model").grid(row=17, column=0, sticky="w")
        self.model_var = tk.StringVar(value="lstm")
        self.model_box = ttk.Combobox(right, textvariable=self.model_var,
                                      values=["lstm", "baseline"], state="readonly", width=12)
        self.model_box.grid(row=17, column=1, sticky="e")
        ttk.Label(right, text="Camera index").grid(row=18, column=0, sticky="w", pady=2)
        self.cam_var = tk.IntVar(value=0)
        self.cam_box = ttk.Spinbox(right, from_=0, to=5, textvariable=self.cam_var, width=5,
                                   state="readonly")
        self.cam_box.grid(row=18, column=1, sticky="e")
        ttk.Label(right, text="Confidence threshold").grid(row=19, column=0, sticky="w")
        self.thr_var = tk.DoubleVar(value=CONF_THRESHOLD)
        self.thr_lbl = ttk.Label(right, text=f"{CONF_THRESHOLD:.2f}")
        self.thr_lbl.grid(row=19, column=1, sticky="e")
        ttk.Scale(right, from_=0.1, to=0.95, variable=self.thr_var,
                  command=self.on_threshold).grid(row=20, column=0, columnspan=2, sticky="we")
        self.speak_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(right, text="Speak recognized signs", variable=self.speak_var,
                        command=self.on_speak_toggle).grid(row=21, column=0, columnspan=2,
                                                           sticky="w", pady=2)

        self.start_btn = ttk.Button(right, text="Start camera", command=self.toggle_camera)
        self.start_btn.grid(row=22, column=0, columnspan=2, sticky="we", pady=(8, 0), ipady=6)

        self.info_var = tk.StringVar(value="")
        ttk.Label(right, textvariable=self.info_var, foreground=GREY).grid(
            row=23, column=0, columnspan=2, sticky="w", pady=(6, 0))

    # ---------------------------------------------------------------- callbacks
    def on_threshold(self, _=None):
        v = self.thr_var.get()
        self.thr_lbl.configure(text=f"{v:.2f}")
        if self.worker:
            self.worker.threshold = v

    def on_speak_toggle(self):
        self.speaker.enabled = self.speak_var.get()

    def toggle_camera(self):
        if self.worker is None:
            self.start()
        else:
            self.stop()

    def start(self):
        self.worker = Worker(self.model_var.get(), self.cam_var.get(), self.cache,
                             self.thr_var.get())
        self.worker.start()
        self.start_btn.configure(text="Stop camera")
        self.model_box.state(["disabled"])
        self.cam_box.state(["disabled"])
        self.set_status("Starting...", ORANGE)

    def stop(self):
        if self.worker:
            self.worker.stop()
            self.start_btn.state(["disabled"])
            self.status_var.set("Stopping...")

    def clear(self):
        self.sentence.clear()
        self.sentence_var.set("")
        self.result_var.set("-")
        self.result_lbl.configure(fg=GREY)
        self.conf_bar["value"] = 0
        self.show_top3([])

    def copy(self):
        self.clipboard_clear()
        self.clipboard_append(" ".join(self.sentence))

    def speak_all(self):
        if self.sentence:
            self.speaker.enabled = True
            self.speaker.say(" ".join(self.sentence).lower())
            self.speaker.enabled = self.speak_var.get()

    def on_close(self):
        if self.worker:
            self.worker.stop()
            self.worker.join(timeout=2)
        self.destroy()

    # ----------------------------------------------------------------- display
    def show_placeholder(self):
        self.video.configure(image=self.blank, text="Camera off\n\nPress \"Start camera\"")

    def show_top3(self, top3):
        for i, (name, pct, bar) in enumerate(self.top_rows):
            if i < len(top3):
                name.configure(text=f"{i + 1}. {pretty(top3[i][0])}")
                pct.configure(text=f"{top3[i][1]:.0%}")
                bar["value"] = top3[i][1] * 100
            else:
                name.configure(text="")
                pct.configure(text="")
                bar["value"] = 0

    def set_status(self, text, color):
        self.status_var.set(text)
        self.status.configure(fg=color)

    def handle_event(self, ev):
        kind = ev[0]
        if kind == "loading":
            self.set_status(f"Loading {ev[1]} model...", ORANGE)
        elif kind == "ready":
            self.set_status("Ready - raise your hands to sign", GREEN)
        elif kind == "short":
            self.set_status("Too short - try again", ORANGE)
            self.hold_until = time.time() + 1.5
        elif kind == "result":
            top3, accepted = ev[1], ev[2]
            self.show_top3(top3)
            name, p = top3[0]
            self.conf_bar["value"] = p * 100
            if accepted:
                self.result_var.set(pretty(name).upper())
                self.result_lbl.configure(fg=GREEN)
                self.sentence.append(pretty(name))
                self.sentence_var.set(" ".join(self.sentence))
                self.speaker.say(pretty(name).lower())
            else:
                self.result_var.set("Not sure")
                self.result_lbl.configure(fg=ORANGE)
        elif kind == "error":
            messagebox.showerror("Error", ev[1])
        elif kind == "stopped":
            self.worker = None
            self.start_btn.configure(text="Start camera")
            self.start_btn.state(["!disabled"])
            self.model_box.state(["!disabled"])
            self.cam_box.state(["!disabled"])
            self.was_active = False
            self.set_status("Camera off", GREY)
            self.info_var.set("")
            self.show_placeholder()

    def refresh(self):
        w = self.worker
        if w is not None:
            try:
                while True:
                    self.handle_event(w.events.get_nowait())
                    if self.worker is None:          # a 'stopped' event was handled
                        break
            except queue.Empty:
                pass
        w = self.worker
        if w is not None:
            with w.lock:
                data, w.latest = w.latest, None
            if data is not None:
                rgb, active, elapsed, found, fps, infer = data
                img = ImageTk.PhotoImage(Image.fromarray(rgb))
                self.video.configure(image=img, text="")
                self.video.image = img               # keep a reference
                if active:
                    self.was_active = True
                    self.set_status(f"RECORDING sign...  {elapsed:.1f}s", RED)
                elif self.was_active and time.time() >= self.hold_until:
                    self.was_active = False
                    self.set_status("Ready - raise your hands to sign", GREEN)
                self.info_var.set(f"{fps:.0f} FPS | model {infer:.0f} ms | "
                                  f"hands {'detected' if found else 'not visible'}")
        self.after(15, self.refresh)


if __name__ == "__main__":
    App().mainloop()
