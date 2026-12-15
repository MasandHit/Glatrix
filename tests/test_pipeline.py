import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pytest
from synthetic import make
from glatrix.features import (frame_features, FEATURE_DIM, resample, add_deltas, mirror)
from glatrix.recognizer import Segmenter
from glatrix.context import ConversationContext

SIGNS = ["hello", "goodbye", "yes", "no", "thank_you", "help"]


def fake_pose(shift=(0, 0), scale=1.0):
    p = np.zeros((33, 3), np.float32)
    p[0] = [0.5, 0.3, 0]; p[11] = [0.4, 0.5, 0]; p[12] = [0.6, 0.5, 0]
    p[13] = [0.35, 0.65, 0]; p[14] = [0.65, 0.65, 0]; p[15] = [0.3, 0.8, 0]; p[16] = [0.7, 0.8, 0]
    c = np.array([0.5, 0.5, 0], np.float32)
    p = (p - c) * scale + c
    p[:, :2] += np.array(shift, np.float32)
    return p


def fake_hand(pose_shift=(0, 0), scale=1.0, seed=1):
    rng = np.random.default_rng(seed)
    h = rng.uniform(0.3, 0.7, (21, 3)).astype(np.float32); h[:, 2] *= 0.1
    c = np.array([0.5, 0.5, 0], np.float32)
    h = (h - c) * scale + c
    h[:, :2] += np.array(pose_shift, np.float32)
    return h


def test_feature_shape_and_scale_translation_invariance():
    a = frame_features(fake_pose(), [fake_hand(), None])
    b = frame_features(fake_pose((0.1, -0.05), 0.6), [fake_hand((0.1, -0.05), 0.6), None])
    assert a.shape == (FEATURE_DIM,)
    # body-frame x,y features should match after the signer moves / steps back
    assert np.allclose(a[:14], b[:14], atol=1e-4)
    assert np.allclose(a[-2:], [1, 0]) and np.allclose(b[-2:], [1, 0])


def test_no_body_returns_none():
    assert frame_features(None, [fake_hand(), None]) is None


def test_mirror_twice_is_identity():
    rng = np.random.default_rng(0)
    seq = rng.normal(size=(10, FEATURE_DIM)).astype(np.float32)
    assert np.allclose(mirror(mirror(seq)), seq, atol=1e-6)


def test_resample_and_deltas():
    seq = np.random.rand(17, FEATURE_DIM).astype(np.float32)
    r = resample(seq, 32)
    assert r.shape == (32, FEATURE_DIM)
    assert add_deltas(r).shape == (32, FEATURE_DIM + 126)


def test_segmenter_one_sign():
    hand = np.zeros(FEATURE_DIM, np.float32); hand[-2:] = 1
    empty = np.zeros(FEATURE_DIM, np.float32)
    seg, out = Segmenter(), []
    stream = [empty] * 5 + [hand] * 20 + [empty] * 15 + [None] * 3
    for f in stream:
        s = seg.push(f)
        if s is not None:
            out.append(s)
    assert len(out) == 1 and out[0].shape[0] >= 20


def test_context_phase_boosts_hello_early_and_goodbye_late():
    labels = ["hello", "goodbye", "yes"]
    p = np.array([0.4, 0.4, 0.2])
    ctx = ConversationContext()
    early = ctx.adjust(p, labels)
    assert early[0] > early[1]
    for s in ["yes"] * 5:
        ctx.accept(s)
    late = ctx.adjust(p, labels)
    assert late[1] > late[0]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    import subprocess
    d = tmp_path_factory.mktemp("w")
    make(d / "data", SIGNS, ["s01", "s02", "s03", "s04"], n_per=8, seed=3)
    signs = d / "signs.txt"; signs.write_text("\n".join(SIGNS))
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, "-m", "glatrix.train", "--data", str(d / "data"), "--signs", str(signs),
                        "--out", str(d / "m.pt"), "--epochs", "30", "--test-signers", "s04",
                        "--reports", str(d / "reports")],
                       cwd=root, capture_output=True, text=True)
    print(r.stdout, r.stderr)
    assert r.returncode == 0
    return d, r.stdout


def test_train_unseen_signer_accuracy_and_gate(trained):
    d, out = trained
    assert "held-out signers: ['s04']" in out
    assert "PASS" in out


def test_recognizer_decision(trained):
    d, _ = trained
    from glatrix.recognizer import Recognizer
    rec = Recognizer(str(d / "m.pt"))
    seq = np.load(next((d / "data" / "s04" / "yes").glob("*.npy")))
    dec = rec.decide(seq)
    assert dec.sign == "yes" and len(dec.alternatives) == 3


def test_single_signer_is_flagged_not_valid(tmp_path):
    import subprocess
    make(tmp_path / "data", SIGNS, ["s01"], n_per=8, seed=4)
    (tmp_path / "signs.txt").write_text("\n".join(SIGNS))
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, "-m", "glatrix.train", "--data", str(tmp_path / "data"),
                        "--signs", str(tmp_path / "signs.txt"), "--out", str(tmp_path / "m.pt"), "--epochs", "10",
                        "--reports", str(tmp_path / "reports")],
                       cwd=root, capture_output=True, text=True)
    assert "NOT VALID" in r.stdout


def test_context_rule_matches_plain_label_and_variants():
    from glatrix.context import base_label
    assert base_label("hello_v2") == "hello" and base_label("thank_you") == "thank_you"
    p = np.array([0.4, 0.4, 0.2])
    for hello in ("hello", "hello_v1"):
        early = ConversationContext().adjust(p, [hello, "goodbye", "yes"])
        # hello must be boosted relative to an unrelated sign, not just goodbye pushed down
        assert early[0] / early[2] > p[0] / p[2]


def test_segmenter_keeps_sign_frames_when_tracking_drops_at_end():
    sign = np.zeros(FEATURE_DIM, np.float32); sign[-2:] = 1
    empty = np.zeros(FEATURE_DIM, np.float32)
    seg, out = Segmenter(), []
    # 20 sign frames, then tracking lost for 6 frames, then hands down
    for f in [sign] * 20 + [None] * 6 + [empty] * 10:
        s = seg.push(f)
        if s is not None:
            out.append(s)
    assert len(out) == 1 and out[0].shape[0] == 20


def test_noise_only_touches_visible_hands():
    from glatrix.train import add_noise, POSE_DIM, HAND_DIM
    seq = np.zeros((12, FEATURE_DIM), np.float32)
    seq[:, -2] = 1                      # hand slot 0 visible, slot 1 missing
    out = add_noise(seq, np.random.default_rng(0))
    slot1_body = slice(POSE_DIM + HAND_DIM, POSE_DIM + 2 * HAND_DIM)
    slot1_shape = slice(POSE_DIM + 3 * HAND_DIM, POSE_DIM + 4 * HAND_DIM)
    assert np.all(out[:, slot1_body] == 0) and np.all(out[:, slot1_shape] == 0)
    assert np.any(out[:, POSE_DIM:POSE_DIM + HAND_DIM] != 0)
    assert np.array_equal(out[:, -2:], seq[:, -2:])


def test_single_sign_is_refused(tmp_path):
    import subprocess
    make(tmp_path / "data", ["hello"], ["s01", "s02"], n_per=6, seed=5)
    (tmp_path / "signs.txt").write_text("hello\n")
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, "-m", "glatrix.train", "--data", str(tmp_path / "data"),
                        "--signs", str(tmp_path / "signs.txt"), "--out", str(tmp_path / "m.pt"), "--epochs", "2"],
                       cwd=root, capture_output=True, text=True)
    assert r.returncode != 0 and "at least 2 different signs" in r.stderr
    assert "PASS" not in r.stdout


def test_speaker_text_cleanup():
    from glatrix.live import Speaker
    assert Speaker.clean("hello_v2") == "hello"
    assert Speaker.clean("thank_you") == "thank you"


def test_train_writes_report(trained):
    import json
    d, _ = trained
    reports = list((d / "reports").glob("train-*.json"))
    assert len(reports) == 1
    r = json.loads(reports[0].read_text())
    assert r["status"] == "PASS" and r["test_signers"] == ["s04"] and set(r["labels"]) == set(SIGNS)


def test_cross_validation_holds_out_each_signer(tmp_path):
    import json
    import subprocess
    make(tmp_path / "data", SIGNS[:3], ["s01", "s02", "s03"], n_per=6, seed=6)
    (tmp_path / "signs.txt").write_text("\n".join(SIGNS[:3]))
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, "-m", "glatrix.train", "--data", str(tmp_path / "data"),
                        "--signs", str(tmp_path / "signs.txt"), "--out", str(tmp_path / "m.pt"),
                        "--epochs", "15", "--cv", "--reports", str(tmp_path / "reports")],
                       cwd=root, capture_output=True, text=True)
    print(r.stdout, r.stderr)
    assert r.returncode == 0
    for sg in ("s01", "s02", "s03"):
        assert f"held out {sg}" in r.stdout
    rep = json.loads(next((tmp_path / "reports").glob("*.json")).read_text())
    assert rep["mode"] == "cv" and len(rep["folds"]) == 3
    assert (tmp_path / "m.pt").exists()


def test_datacheck_counts_and_flags_problems(tmp_path):
    from glatrix.datacheck import summarise
    make(tmp_path / "data", ["hello", "yes"], ["s01"], n_per=3, seed=7)
    bad = tmp_path / "data" / "s01" / "yes"
    np.save(bad / "short.npy", np.ones((3, FEATURE_DIM), np.float32))
    np.save(bad / "wrong.npy", np.ones((10, 5), np.float32))
    r = summarise(tmp_path / "data", ["hello", "yes", "help"])
    assert len(r["table"]["s01"]["hello"]) == 3
    assert len(r["table"]["s01"]["yes"]) == 4          # short file still counted, but flagged
    flagged = {Path(f).name for f, _ in r["problems"]}
    assert flagged == {"short.npy", "wrong.npy"}
    assert r["missing"] == ["help"]
