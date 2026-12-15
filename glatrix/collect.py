"""Record labelled sign samples from a webcam.

    python -m glatrix.collect --signer alice

Controls:  [n]/[p] next / previous sign   [SPACE] start/stop recording a sample
           [d] delete last sample of current sign   [q] quit
Each sample is saved as  data/<signer>/<sign>/<timestamp>.npy  (T x 268 features).
Only landmarks are saved, NOT video. That also means volunteers' faces are not
stored (the landmarks are points only).
"""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
from .features import hands_visible

DATA = Path("data")


def load_signs(path="signs.txt"):
    return [l.strip() for l in open(path) if l.strip() and not l.startswith("#")]


def count_samples(signer, sign):
    return len(list((DATA / signer / sign).glob("*.npy")))


def save_sample(signer, sign, frames):
    seq = np.stack(frames).astype(np.float32)
    d = DATA / signer / sign
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{int(time.time() * 1000)}.npy"
    np.save(p, seq)
    return p


def main():
    import cv2
    from .tracker import Tracker, draw, open_camera
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True, help="anonymous id, e.g. s01 (NOT a real name)")
    ap.add_argument("--signs", default="signs.txt")
    ap.add_argument("--camera", type=int, default=0)
    a = ap.parse_args()
    signs = load_signs(a.signs)
    idx, rec, frames, last = 0, False, [], None
    cap, tr = open_camera(a.camera), Tracker()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        feats, raw = tr.process(frame)
        if rec and feats is not None:
            frames.append(feats)
        view = cv2.flip(draw(frame, raw), 1)
        sign = signs[idx]
        n = count_samples(a.signer, sign)
        lines = [f"signer {a.signer}   sign: {sign}   ({idx+1}/{len(signs)})   saved: {n}",
                 "REC" if rec else "idle: SPACE=record  n/p=sign  d=delete last  q=quit",
                 "no body found - step back so shoulders are visible" if feats is None else ""]
        for i, t in enumerate(lines):
            cv2.putText(view, t, (10, 28 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255) if (i == 1 and rec) else (255, 255, 255), 2)
        cv2.imshow("glatrix collect", view)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("n"):
            idx = (idx + 1) % len(signs)
        elif k == ord("p"):
            idx = (idx - 1) % len(signs)
        elif k == ord(" "):
            if not rec:
                rec, frames = True, []
            else:
                rec = False
                if len(frames) >= 8 and hands_visible(np.stack(frames)).sum() >= 4:
                    last = save_sample(a.signer, sign, frames)
                    print("saved", last)
                else:
                    print("sample too short / no hands seen - discarded")
        elif k == ord("d") and last and last.exists():
            last.unlink()
            print("deleted", last)
            last = None


if __name__ == "__main__":
    main()
