"""MediaPipe Hands wrapper: per-frame feature vector (normalized hands + wrist position)."""
import cv2
import numpy as np
import mediapipe as mp
from config import USE_POSITION

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def normalize_hand(pts):
    """(21,3) raw landmarks -> wrist-relative, divided by wrist-to-middle-knuckle length."""
    rel = pts - pts[0]
    scale = np.linalg.norm(rel[9, :2])
    return (rel / max(scale, 1e-6)).astype(np.float32)


class HandExtractor:
    """Up to two hands -> fixed vector. Slot 0 = left, slot 1 = right (as labelled by
    MediaPipe on the mirrored frame). Missing hand = zeros.
    Layout: [2 x 21 x 3 normalized landmarks] + [2 x (wrist_x, wrist_y) centred on 0]."""

    def __init__(self):
        self.hands = mp_hands.Hands(
            static_image_mode=False, max_num_hands=2, model_complexity=0,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self.hands.process(rgb)
        hands = np.zeros((2, 21, 3), np.float32)
        pos = np.zeros((2, 2), np.float32)
        filled = [False, False]
        found = False
        if res.multi_hand_landmarks and res.multi_handedness:
            for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                slot = 0 if hd.classification[0].label == "Left" else 1
                if filled[slot]:
                    slot = 1 - slot
                pts = np.array([[p.x, p.y, p.z] for p in lm.landmark], np.float32)
                hands[slot] = normalize_hand(pts)
                pos[slot] = pts[0, :2] - 0.5
                filled[slot] = True
                found = True
        feats = hands.reshape(-1)
        if USE_POSITION:
            feats = np.concatenate([feats, pos.reshape(-1)])
        return feats, found, res

    @staticmethod
    def draw(frame, res):
        if res.multi_hand_landmarks:
            for lm in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

    def close(self):
        self.hands.close()
