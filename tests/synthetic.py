"""Fake data generator so the pipeline can be tested without a camera.

Each sign gets a random smooth trajectory; each signer adds a personal offset,
speed and noise. Written in the same format as glatrix.collect.
"""
from pathlib import Path
import numpy as np
from glatrix.features import FEATURE_DIM


def make(root, signs, signers, n_per=10, seed=0, T_range=(18, 40)):
    rng = np.random.default_rng(seed)
    templates = {s: np.cumsum(rng.normal(0, 0.3, (6, FEATURE_DIM)), axis=0) for s in signs}
    for sg in signers:
        offset = rng.normal(0, 0.15, FEATURE_DIM)
        for s in signs:
            d = Path(root) / sg / s; d.mkdir(parents=True, exist_ok=True)
            for i in range(n_per):
                T = int(rng.integers(*T_range))
                t = np.linspace(0, 5, T)
                seq = np.stack([np.interp(t, np.arange(6), templates[s][:, k]) for k in range(FEATURE_DIM)], 1)
                seq = seq + offset + rng.normal(0, 0.15, seq.shape)
                seq[:, -2:] = 1.0   # both hands "visible"
                np.save(d / f"{i}.npy", seq.astype(np.float32))
