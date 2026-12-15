"""Load recorded samples and split them BY SIGNER (never by clip)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .features import resample, add_deltas

T_FIXED = 32


def prepare(seq: np.ndarray) -> np.ndarray:
    """Raw (T, 268) -> model input (T_FIXED, 394)."""
    return add_deltas(resample(seq, T_FIXED))


def load_all(root="data", labels: list[str] | None = None):
    """Returns (X list of raw seqs, y label strings, signer ids)."""
    X, y, s = [], [], []
    for signer_dir in sorted(Path(root).iterdir()) if Path(root).exists() else []:
        if not signer_dir.is_dir():
            continue
        for sign_dir in sorted(signer_dir.iterdir()):
            if labels is not None and sign_dir.name not in labels:
                continue
            for f in sorted(sign_dir.glob("*.npy")):
                X.append(np.load(f)); y.append(sign_dir.name); s.append(signer_dir.name)
    return X, y, s


def split_by_signer(signers: list[str], test_signers: list[str] | None = None,
                    n_test: int = 1, seed: int = 0):
    uniq = sorted(set(signers))
    if len(uniq) < 2:
        return None, None, uniq
    if test_signers is None:
        rng = np.random.default_rng(seed)
        test_signers = list(rng.choice(uniq, size=min(n_test, len(uniq) - 1), replace=False))
    tr = [i for i, s in enumerate(signers) if s not in test_signers]
    te = [i for i, s in enumerate(signers) if s in test_signers]
    return tr, te, list(test_signers)
