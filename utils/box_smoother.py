"""Bounding-box stabilizer for continuous football tracking.

Two mechanisms on top of the detector+tracker output:

1. EMA smoothing   — removes per-frame jitter/flicker in box coordinates.
2. Gap filling     — when the detector misses the ball for up to `max_gap`
                     frames, the box is extrapolated with a constant-velocity
                     motion model, so the football ALWAYS has a bounding box.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BallState:
    cx: float = 0.0
    cy: float = 0.0
    w: float = 0.0
    h: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    conf: float = 0.0
    missed: int = 0
    initialized: bool = False
    trail: deque = field(default_factory=lambda: deque(maxlen=64))


class BoxSmoother:
    def __init__(self, ema_alpha: float = 0.35, max_gap: int = 12,
                 trail_length: int = 32):
        self.alpha = float(ema_alpha)
        self.max_gap = int(max_gap)
        self.s = BallState(trail=deque(maxlen=trail_length))

    def update(self, det: np.ndarray | None):
        """det = [cx, cy, w, h, conf] in pixels, or None if ball not detected.

        Returns (cx, cy, w, h, conf, predicted:boolean) or None if no box
        can be produced (never seen / gap exceeded).
        """
        s = self.s
        if det is not None:
            cx, cy, w, h, conf = map(float, det)
            if not s.initialized:
                s.cx, s.cy, s.w, s.h = cx, cy, w, h
                s.initialized = True
            else:
                a = self.alpha
                px, py = s.cx, s.cy
                s.cx = a * cx + (1 - a) * s.cx
                s.cy = a * cy + (1 - a) * s.cy
                s.w = a * w + (1 - a) * s.w
                s.h = a * h + (1 - a) * s.h
                # velocity from smoothed-position deltas (stable, no overshoot)
                s.vx = a * (s.cx - px) + (1 - a) * s.vx
                s.vy = a * (s.cy - py) + (1 - a) * s.vy
            s.conf, s.missed = conf, 0
            s.trail.append((int(s.cx), int(s.cy)))
            return s.cx, s.cy, s.w, s.h, s.conf, False

        # ---- detector missed this frame: constant-velocity prediction ----
        if not s.initialized:
            return None
        s.missed += 1
        if s.missed > self.max_gap:
            s.initialized = False
            s.trail.clear()
            return None
        s.cx += s.vx
        s.cy += s.vy
        s.conf *= 0.9                       # decay confidence while predicting
        s.trail.append((int(s.cx), int(s.cy)))
        return s.cx, s.cy, s.w, s.h, s.conf, True

    @property
    def trail(self):
        return list(self.s.trail)
