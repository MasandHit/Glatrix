"""Live logic that does not need a camera: segmentation + prediction + decision.

Kept separate from live.py so it can be tested with recorded/synthetic data.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from .dataset import prepare
from .features import hands_visible
from .model import SignNet
from .context import ConversationContext


class Segmenter:
    """Cuts a continuous stream of frame features into one-sign segments.

    A segment starts when hands appear and ends when they have been gone for
    `end_gap` frames (e.g. hands dropped back to the lap). Crude but a good v0.
    Real continuous signing needs a better method later.
    """

    def __init__(self, start_frames=3, end_gap=10, min_len=8, max_len=90):
        self.start_frames, self.end_gap = start_frames, end_gap
        self.min_len, self.max_len = min_len, max_len
        self.buf: list[np.ndarray] = []
        self.active, self.gap, self.seen = False, 0, 0
        self.tail = 0   # hands-down frames buffered since the hands were last seen

    def push(self, feats: np.ndarray | None):
        """Feed one frame (or None if tracking failed). Returns a (T,D) segment or None."""
        vis = feats is not None and bool(hands_visible(feats)[0])
        if not self.active:
            if vis:
                self.buf.append(feats); self.seen += 1
                if self.seen >= self.start_frames:
                    self.active, self.gap = True, 0
            else:
                self.buf, self.seen = [], 0
            return None
        if vis:
            self.buf.append(feats); self.gap = 0; self.tail = 0
        else:
            self.gap += 1
            if feats is not None:          # tracking lost (None) frames are not buffered
                self.buf.append(feats); self.tail += 1
        if self.gap >= self.end_gap or len(self.buf) >= self.max_len:
            # drop only the hands-down frames we actually buffered at the end
            seg = self.buf[:len(self.buf) - self.tail] if self.tail else self.buf
            self.buf, self.active, self.gap, self.seen, self.tail = [], False, 0, 0, 0
            if len(seg) >= self.min_len:
                return np.stack(seg)
        return None


@dataclass
class Decision:
    sign: str | None        # best guess after context adjustment
    prob: float
    alternatives: list      # [(sign, prob), ...] top 3
    status: str             # "confident" | "ask"


class Recognizer:
    def __init__(self, path="models/glatrix.pt", accept=0.80, margin=0.20):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.labels = ck["labels"]
        self.model = SignNet(ck["in_dim"], len(self.labels))
        self.model.load_state_dict(ck["state"]); self.model.eval()
        self.accept, self.margin = accept, margin
        self.valid_split = ck.get("valid_split", False)
        self.heldout_acc = ck.get("heldout_acc")

    @torch.no_grad()
    def probs(self, segment: np.ndarray) -> np.ndarray:
        x = torch.tensor(prepare(segment))[None]
        return torch.softmax(self.model(x), 1)[0].numpy()

    def decide(self, segment: np.ndarray, ctx: ConversationContext | None = None) -> Decision:
        p = self.probs(segment)
        if ctx is not None:
            p = ctx.adjust(p, self.labels)
        order = np.argsort(-p)
        top = [(self.labels[i], float(p[i])) for i in order[:3]]
        confident = p[order[0]] >= self.accept and (p[order[0]] - p[order[1]]) >= self.margin
        return Decision(top[0][0], top[0][1], top, "confident" if confident else "ask")
