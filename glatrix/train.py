"""Train + evaluate. The test set is made of PEOPLE THE MODEL NEVER SAW.

    python -m glatrix.train --data data --signs signs.txt
    python -m glatrix.train --test-signers s03,s04        # choose held-out people
    python -m glatrix.train --cv                          # hold out EACH signer in turn

Every run writes a JSON report to reports/ so runs can be compared later.
"""
from __future__ import annotations
import argparse
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from .dataset import load_all, split_by_signer, prepare, T_FIXED
from .features import mirror, FEATURE_DIM, POSE_IDX, N_HAND_PTS
from .model import SignNet

POSE_DIM = len(POSE_IDX) * 2          # 14
HAND_DIM = N_HAND_PTS * 3              # 63 numbers per hand block


def add_noise(seq: np.ndarray, rng, sigma: float = 0.01) -> np.ndarray:
    """Small jitter on pose and on VISIBLE hands only.

    Missing hands are stored as zeros; jittering them would teach the model that
    "no hand" looks like a shaky hand near the chest.
    """
    seq = seq.copy()
    seq[:, :POSE_DIM] += rng.normal(0, sigma, (len(seq), POSE_DIM)).astype(np.float32)
    for slot in (0, 1):
        present = seq[:, FEATURE_DIM - 2 + slot] > 0
        for start in (POSE_DIM + slot * HAND_DIM, POSE_DIM + (2 + slot) * HAND_DIM):
            cols = slice(start, start + HAND_DIM)
            noise = rng.normal(0, sigma, (len(seq), HAND_DIM)).astype(np.float32)
            seq[:, cols] += noise * present[:, None]
    return seq


def augment(raw: np.ndarray, rng, do_mirror: bool) -> np.ndarray:
    T = raw.shape[0]
    cut_a = int(rng.integers(0, max(1, int(0.12 * T)) + 1))
    cut_b = int(rng.integers(0, max(1, int(0.12 * T)) + 1))
    seq = raw[cut_a:max(cut_a + 4, T - cut_b)].copy()
    seq = add_noise(seq, rng)
    if do_mirror and rng.random() < 0.5:
        seq = mirror(seq)
    return seq


def build(raws, ys, n_aug, rng, do_mirror):
    X, Y = [], []
    for r, y in zip(raws, ys):
        X.append(prepare(r)); Y.append(y)
        for _ in range(n_aug):
            X.append(prepare(augment(r, rng, do_mirror))); Y.append(y)
    return torch.tensor(np.stack(X)), torch.tensor(Y)


@torch.no_grad()
def evaluate(model, X, Y, labels):
    model.eval()
    pred = model(X).argmax(1)
    acc = (pred == Y).float().mean().item()
    per = {}
    for i, name in enumerate(labels):
        m = Y == i
        if m.any():
            per[name] = (pred[m] == i).float().mean().item()
    conf = Counter()
    for t, p in zip(Y.tolist(), pred.tolist()):
        if t != p:
            conf[(labels[t], labels[p])] += 1
    return acc, per, conf


def fit(Xtr, Ytr, n_labels, epochs, log=None):
    """Train a fresh SignNet. `log(epoch, model)` is called every 10 epochs."""
    model = SignNet(Xtr.shape[2], n_labels)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]
            opt.zero_grad(); loss_fn(model(Xtr[b]), Ytr[b]).backward(); opt.step()
        sched.step()
        if log and ((ep + 1) % 10 == 0 or ep == epochs - 1):
            log(ep + 1, model)
    return model


def print_results(per, conf, n_test):
    print(f"\nPer-sign accuracy on held-out data ({n_test} test clips):")
    for k_, v in sorted(per.items(), key=lambda kv: kv[1]):
        print(f"  {k_:14s} {v:5.2f}")
    if conf:
        print("\nMost confused pairs (true -> predicted):")
        for (t, p), n in conf.most_common(5):
            print(f"  {t} -> {p}: {n}x")


def cross_validate(raws, y_all, signers, labels, a, rng):
    """Leave-one-signer-out: each signer is the unseen test person once.

    Much more trustworthy than a single split when there are only a few
    signers, because one unusual person can't make or break the score.
    """
    folds, per_sum, per_n, conf_all = [], Counter(), Counter(), Counter()
    for held in sorted(set(signers)):
        tr = [i for i, s in enumerate(signers) if s != held]
        te = [i for i, s in enumerate(signers) if s == held]
        Xtr, Ytr = build([raws[i] for i in tr], [y_all[i] for i in tr], a.aug, rng, a.mirror_aug)
        Xte, Yte = build([raws[i] for i in te], [y_all[i] for i in te], 0, rng, False)
        model = fit(Xtr, Ytr, len(labels), a.epochs)
        acc, per, conf = evaluate(model, Xte, Yte, labels)
        print(f"  held out {held:8s} accuracy {acc:.3f}  ({len(te)} clips)")
        folds.append({"held_out": held, "accuracy": acc, "n_test": len(te), "per_sign": per})
        for k_, v in per.items():
            per_sum[k_] += v; per_n[k_] += 1
        conf_all.update(conf)
    mean = float(np.mean([f["accuracy"] for f in folds]))
    worst = min(folds, key=lambda f: f["accuracy"])
    per_mean = {k_: per_sum[k_] / per_n[k_] for k_ in per_sum}
    print_results(per_mean, conf_all, sum(f["n_test"] for f in folds))
    print(f"\nmean accuracy over {len(folds)} held-out signers: {mean:.1%}   "
          f"worst: {worst['accuracy']:.1%} ({worst['held_out']})")
    return mean, per_mean, conf_all, folds


def write_report(a, report: dict) -> Path:
    out = Path(a.reports); out.mkdir(parents=True, exist_ok=True)
    p = out / f"train-{time.strftime('%Y%m%d-%H%M%S')}.json"
    p.write_text(json.dumps(report, indent=2))
    print("report", p)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--signs", default="signs.txt")
    ap.add_argument("--out", default="models/glatrix.pt")
    ap.add_argument("--reports", default="reports", help="folder for the JSON run report")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--aug", type=int, default=6, help="augmented copies per training sample")
    ap.add_argument("--mirror-aug", action="store_true", help="also train on left/right mirrored copies")
    ap.add_argument("--test-signers", default=None)
    ap.add_argument("--cv", action="store_true",
                    help="leave-one-signer-out: hold out each signer in turn, gate on the mean")
    ap.add_argument("--gate", type=float, default=0.85, help="accuracy needed to pass Stage 1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)

    wanted = [l.strip() for l in open(a.signs) if l.strip() and not l.startswith("#")]
    raws, names, signers = load_all(a.data, wanted)
    if not raws:
        raise SystemExit("No data found. Record some with: python -m glatrix.collect --signer s01")
    labels = [s for s in wanted if s in set(names)]
    if len(labels) < 2:
        raise SystemExit(f"Only {len(labels)} sign(s) recorded ({', '.join(labels) or 'none'}). "
                         "Training needs at least 2 different signs; with one sign every "
                         "guess is trivially 'right'. Record another sign first.")
    y_all = [labels.index(n) for n in names]
    n_signers = len(set(signers))
    print(f"{len(raws)} samples, {n_signers} signer(s), {len(labels)} signs")
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "labels": labels,
              "n_samples": len(raws), "signers": sorted(set(signers)),
              "counts": {f"{s}/{n}": c for (s, n), c in sorted(Counter(zip(signers, names)).items())},
              "args": {k: v for k, v in vars(a).items()}, "gate": a.gate}

    if a.cv:
        if n_signers < 2:
            raise SystemExit("--cv needs at least 2 signers.")
        print("leave-one-signer-out evaluation:")
        acc, per, conf, folds = cross_validate(raws, y_all, signers, labels, a, rng)
        valid, test_signers = True, "each signer in turn"
        report.update({"mode": "cv", "folds": folds})
    else:
        ts = a.test_signers.split(",") if a.test_signers else None
        tr, te, test_signers = split_by_signer(signers, ts, seed=a.seed)
        valid = tr is not None
        if not valid:
            print("\n!! Only one signer found. Falling back to a random clip split.")
            print("!! That number is NOT trustworthy: the same person is in train and test.\n")
            idx = rng.permutation(len(raws)); k = max(1, int(0.2 * len(idx)))
            te, tr = list(idx[:k]), list(idx[k:])
        else:
            print("held-out signers:", test_signers)
        Xtr, Ytr = build([raws[i] for i in tr], [y_all[i] for i in tr], a.aug, rng, a.mirror_aug)
        Xte, Yte = build([raws[i] for i in te], [y_all[i] for i in te], 0, rng, False)

        def log(ep, m):
            print(f"epoch {ep:3d}  held-out accuracy {evaluate(m, Xte, Yte, labels)[0]:.3f}")
        model = fit(Xtr, Ytr, len(labels), a.epochs, log)
        acc, per, conf = evaluate(model, Xte, Yte, labels)
        print_results(per, conf, len(te))
        report.update({"mode": "split", "test_signers": test_signers if valid else None,
                       "n_test": len(te)})

    status = "PASS" if (valid and acc >= a.gate) else ("FAIL" if valid else "NOT VALID (1 signer)")
    print(f"\nStage 1 gate ({a.gate:.0%} on unseen signers): {status}  (accuracy {acc:.1%})")
    report.update({"accuracy": acc, "status": status, "valid": valid, "per_sign": per,
                   "confused": [{"true": t, "pred": p, "n": n} for (t, p), n in conf.most_common()]})

    if a.cv:
        # the deployable model learns from everyone; its score is the CV mean above
        print("\ntraining final model on all signers ...")
        Xall, Yall = build(raws, y_all, a.aug, rng, a.mirror_aug)
        model, in_dim = fit(Xall, Yall, len(labels), a.epochs), Xall.shape[2]
    else:
        in_dim = Xtr.shape[2]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "labels": labels, "in_dim": in_dim,
                "t": T_FIXED, "test_signers": test_signers if valid else None,
                "heldout_acc": acc, "valid_split": valid}, a.out)
    print("saved", a.out)
    report["model"] = str(a.out)
    write_report(a, report)
    return acc, valid


if __name__ == "__main__":
    main()
