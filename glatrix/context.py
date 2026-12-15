"""Conversation-state heuristics to help pick between look-alike signs.

This is deliberately simple (rules, no AI). Edit CONTEXT_RULES to taste.
IMPORTANT: confirm with a Deaf ASL signer which signs are really ambiguous in
practice. Only add rules for confusions you actually MEASURE (see the
'most confused pairs' printout from training).
"""
from __future__ import annotations
import time
import numpy as np

# sign -> {"phase": "start"|"end", "weight": multiplier applied in that phase}
CONTEXT_RULES: dict[str, dict] = {
    "hello_v1": {"phase": "start", "weight": 3.0},
    "hello_v2": {"phase": "start", "weight": 3.0},
    "goodbye":  {"phase": "end",   "weight": 3.0},
}


class ConversationContext:
    def __init__(self, start_window_s=15.0, start_window_signs=2, end_after_signs=4):
        self.start_window_s = start_window_s
        self.start_window_signs = start_window_signs
        self.end_after_signs = end_after_signs
        self.reset()

    def reset(self):
        self.t0 = time.time()
        self.signs: list[str] = []

    def phase(self) -> str:
        early = (time.time() - self.t0 < self.start_window_s
                 and len(self.signs) < self.start_window_signs)
        if early:
            return "start"
        if len(self.signs) >= self.end_after_signs:
            return "end"
        return "middle"

    def adjust(self, probs: np.ndarray, labels: list[str]) -> np.ndarray:
        """Re-weight model probabilities by conversation phase, then renormalise."""
        ph = self.phase()
        p = probs.copy()
        for i, name in enumerate(labels):
            rule = CONTEXT_RULES.get(name)
            if rule is None:
                continue
            if ph == rule["phase"]:
                p[i] *= rule["weight"]
            elif ph != "middle":
                p[i] /= rule["weight"]
        return p / p.sum()

    def accept(self, sign: str):
        self.signs.append(sign)
