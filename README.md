# Glatrix starter kit (Stage 0–1: recognition)

Records ASL signs from a webcam as hand/body **landmarks** (no video saved), trains a
small model, tests it on **people it has never seen**, and runs a live demo with a
confirm step. This is Stage 1 of `glatrix-project-brief.md`.

## Setup (once)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # use Python 3.10-3.12 if mediapipe won't install
python -m glatrix.tracker --download                    # downloads the 2 MediaPipe model files
python -m glatrix.tracker --preview                     # CHECK: you should see dots on hands + body
```
The tracker/camera files were NOT run end-to-end by the author (no webcam, model
download blocked). Everything else (features, segmentation, training, evaluation,
context rules) is covered by `pytest tests` on synthetic data. If `--preview` fails,
that is the first thing to fix.

## Workflow
1. Edit `signs.txt` (starter list is a placeholder). Have a Deaf ASL signer review it.
2. Record: `python -m glatrix.collect --signer s01` (anonymous id, not a real name).
   Aim for 20+ samples per sign per person, vary lighting/background/speed.
   Also do some sessions with the camera head-mounted (hat/glasses frame).
3. Get at least 3-4 different signers (more is much better).
4. Check the data: `python -m glatrix.datacheck`. Shows clips per signer and sign,
   whether you have enough to train, and any broken or suspicious recordings.
5. Train + test: `python -m glatrix.train` (or `--test-signers s03,s04`).
   It prints per-sign accuracy, the most confused pairs, and a PASS/FAIL for the 85% gate.
   With only a few signers, prefer `python -m glatrix.train --cv`: every signer is the
   unseen test person once, and the gate uses the average. Each run saves a JSON report
   in `reports/` (git-ignored) so you can compare runs.
6. Live demo: `python -m glatrix.live`. Hands down = end of sign. Press `y` to accept/speak.

## Development
`pip install -r requirements-dev.txt`, then `ruff check .` and `python -m pytest tests`.
GitHub runs both on every pull request.

## Important notes
- `data/` holds volunteer recordings. Don't commit or share it; get written consent first.
- With one signer, the printed accuracy is NOT valid (same person in train and test).
- Context rules (hello at the start / goodbye at the end) are in `glatrix/context.py`.
  Only keep a rule if training shows those signs really get confused.
- Segmentation is crude (hands visible = signing). Fine for isolated signs; real
  sentences need a better method later.
- Not covered yet: speech-to-text for the other person, glasses hardware, phone app.
