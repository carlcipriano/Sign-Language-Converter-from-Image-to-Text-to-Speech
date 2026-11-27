"""Finds where a sign starts and ends, and turns it into a fixed-length sequence.

The SAME logic is used offline (FSL-105 clips) and live (webcam), so training and
real-time input look alike: hands appear -> sign -> hands leave -> classify.
"""
from collections import deque
import numpy as np
from config import *


def resample(ts, feats, t0, t1, n=SEQ_LEN):
    """n frames evenly spaced between t0 and t1 (nearest frame). Time-normalized."""
    ts = np.asarray(ts, float)
    feats = np.asarray(feats, np.float32)
    targets = np.linspace(t0, t1, n)
    idx = np.abs(ts[None, :] - targets[:, None]).argmin(axis=1)
    return feats[idx]


def finalize(ts, feats, found):
    """Trim to the span where a hand is visible, then resample. None if too short."""
    ts = np.asarray(ts, float)
    found = np.asarray(found, bool)
    if found.sum() < MIN_HAND_FRAMES:
        return None
    idx = np.flatnonzero(found)
    t0 = max(ts[idx[0]] - PAD_S, ts[0])
    t1 = min(ts[idx[-1]] + PAD_S, ts[-1])
    if t1 - t0 < MIN_SEG_S:
        return None
    keep = (ts >= t0) & (ts <= t1)
    return resample(ts[keep], np.asarray(feats)[keep], t0, t1)


class SignSegmenter:
    """Live state machine. Call update() once per frame."""

    def __init__(self):
        self.preroll = deque()
        self.wait_release = False
        self._reset()

    def _reset(self):
        self.active = False
        self.buf = []
        self.run = 0
        self.start_t = 0.0
        self.last_found_t = 0.0

    def elapsed(self, t):
        return t - self.start_t if self.active else 0.0

    def update(self, t, feats, found):
        """Returns (finished, sequence_or_None)."""
        if not self.active:
            self.preroll.append((t, feats, found))
            while self.preroll and t - self.preroll[0][0] > PREROLL_S:
                self.preroll.popleft()
            if self.wait_release:               # previous sign hit the time limit
                if not found:
                    self.wait_release = False
                return False, None
            self.run = self.run + 1 if found else 0
            if self.run >= START_FRAMES:
                self.active = True
                self.buf = list(self.preroll)
                self.start_t = self.buf[0][0]
                self.last_found_t = t
            return False, None

        self.buf.append((t, feats, found))
        if found:
            self.last_found_t = t
        timed_out = t - self.start_t >= MAX_SEG_S
        if t - self.last_found_t >= END_GAP_S or timed_out:
            ts, fs, fl = zip(*self.buf)
            if timed_out and found:
                self.wait_release = True
            self._reset()
            self.preroll.clear()
            return True, finalize(ts, fs, fl)
        return False, None
