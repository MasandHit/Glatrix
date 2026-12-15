"""Summarise and sanity-check recorded data before training.

    python -m glatrix.datacheck                 # table + problems
    python -m glatrix.datacheck --data data --signs signs.txt

Prints how many clips each signer has for each sign, clip lengths, how often
hands were tracked, and lists files that look broken (too short, hands mostly
missing, wrong shape, NaN). It never deletes anything.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from .features import FEATURE_DIM, hands_visible

MIN_FRAMES = 8          # same minimum as collect.py
MIN_HANDS_FRAC = 0.3    # hands visible in less than 30% of frames = suspicious


def check_file(path: Path) -> tuple[dict | None, str | None]:
    """Returns (stats, problem). stats is None if the file can't be used at all."""
    try:
        a = np.load(path)
    except Exception as e:
        return None, f"cannot load ({e.__class__.__name__})"
    if a.ndim != 2 or a.shape[1] != FEATURE_DIM:
        return None, f"wrong shape {a.shape}, expected (frames, {FEATURE_DIM})"
    if not np.isfinite(a).all():
        return None, "contains NaN/inf"
    frac = float(hands_visible(a).mean()) if len(a) else 0.0
    stats = {"frames": len(a), "hands_frac": frac}
    if len(a) < MIN_FRAMES:
        return stats, f"only {len(a)} frames"
    if frac < MIN_HANDS_FRAC:
        return stats, f"hands visible in only {frac:.0%} of frames"
    return stats, None


def summarise(root: str | Path = "data", wanted: list[str] | None = None) -> dict:
    root = Path(root)
    table: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    problems: list[tuple[str, str]] = []
    if root.exists():
        for f in sorted(root.glob("*/*/*.npy")):
            signer, sign = f.parent.parent.name, f.parent.name
            stats, prob = check_file(f)
            if prob:
                problems.append((str(f), prob))
            if stats is not None:
                table[signer][sign].append(stats)
    signs = sorted({s for d in table.values() for s in d})
    missing = [s for s in (wanted or []) if s not in signs]
    unknown = [s for s in signs if wanted is not None and s not in wanted]
    return {"table": table, "signs": signs, "problems": problems,
            "missing": missing, "unknown": unknown}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--signs", default="signs.txt")
    a = ap.parse_args()
    wanted = None
    if Path(a.signs).exists():
        wanted = [l.strip() for l in open(a.signs) if l.strip() and not l.startswith("#")]
    r = summarise(a.data, wanted)
    table, signs = r["table"], r["signs"]
    if not table:
        raise SystemExit(f"No recordings found in {a.data}/<signer>/<sign>/*.npy")

    signers = sorted(table)
    w = max(10, *(len(s) for s in signs))
    print("Clips per sign (rows) and signer (columns):\n")
    print(" " * w + "".join(f"{s:>8s}" for s in signers) + "   total")
    for sign in signs:
        row = [len(table[sg].get(sign, [])) for sg in signers]
        print(f"{sign:{w}s}" + "".join(f"{n:8d}" for n in row) + f"{sum(row):8d}")

    allstats = [st for d in table.values() for lst in d.values() for st in lst]
    frames = np.array([st["frames"] for st in allstats])
    hands = np.array([st["hands_frac"] for st in allstats])
    print(f"\n{len(allstats)} usable clips. Frames per clip: median {np.median(frames):.0f}, "
          f"min {frames.min()}, max {frames.max()}. Hands visible: median {np.median(hands):.0%} of frames.")

    print("\nReadiness for training:")
    print(f"  signs recorded:   {len(signs)}  {'OK' if len(signs) >= 2 else '-> need at least 2'}")
    print(f"  signers:          {len(signers)}  "
          f"{'OK' if len(signers) >= 2 else '-> need at least 2 for a valid (unseen-person) test'}")
    thin = [(sg, s, len(table[sg].get(s, []))) for sg in signers for s in signs
            if len(table[sg].get(s, [])) < 10]
    if thin:
        print("  under 10 clips:   " + ", ".join(f"{sg}/{s} ({n})" for sg, s, n in thin))
    if r["missing"]:
        print("  in signs.txt but not recorded: " + ", ".join(r["missing"]))
    if r["unknown"]:
        print("  recorded but not in signs.txt (ignored by training): " + ", ".join(r["unknown"]))

    if r["problems"]:
        print(f"\n{len(r['problems'])} suspicious file(s) (check them, re-record if needed):")
        for f, why in r["problems"]:
            print(f"  {f}: {why}")
    else:
        print("\nNo suspicious files.")


if __name__ == "__main__":
    main()
