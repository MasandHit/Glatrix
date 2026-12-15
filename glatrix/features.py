"""Turn raw tracker output into a fixed-size feature vector per frame.

Pure numpy (no camera / mediapipe needed) so it can be unit-tested anywhere.

Per frame we keep:
  * upper-body pose points (nose, shoulders, elbows, wrists): x, y   -> 14
  * two hands (slot 0 and slot 1), 21 points each, in the BODY frame  -> 2*63
  * the same hands relative to their own wrist, scaled by hand size   -> 2*63
  * two presence flags (is each hand visible)                          -> 2
Total = 14 + 126 + 126 + 2 = 268 dims.

Body frame: origin = midpoint of the shoulders, scale = shoulder width.
This makes features roughly independent of where the signer stands and how far
they are from the camera.
"""
from __future__ import annotations
import numpy as np

# Indices into MediaPipe's 33-point pose model.
POSE_IDX = [0, 11, 12, 13, 14, 15, 16]  # nose, shoulders, elbows, wrists
N_HAND_PTS = 21
FEATURE_DIM = len(POSE_IDX) * 2 + 2 * N_HAND_PTS * 3 * 2 + 2  # 268


def _body_frame(pose: np.ndarray | None):
    """pose: (33,3+) array or None. Returns (origin(2,), scale float) or None."""
    if pose is None:
        return None
    ls, rs = pose[11, :2], pose[12, :2]
    scale = float(np.linalg.norm(ls - rs))
    if scale < 1e-4:
        return None
    return (ls + rs) / 2.0, scale


def frame_features(pose: np.ndarray | None,
                   hands: list[np.ndarray | None]) -> np.ndarray | None:
    """Build one frame's feature vector.

    pose  : (33, >=2) normalized image coords, or None if no person found.
    hands : [slot0, slot1], each (21, 3) normalized coords or None.
    Returns (268,) float32, or None if there is no usable body frame.
    """
    frame = _body_frame(pose)
    if frame is None:
        return None
    origin, scale = frame

    pose_f = ((pose[POSE_IDX, :2] - origin) / scale).reshape(-1)

    body_hands, shape_hands, present = [], [], []
    for h in hands:
        if h is None:
            body_hands.append(np.zeros((N_HAND_PTS, 3), np.float32))
            shape_hands.append(np.zeros((N_HAND_PTS, 3), np.float32))
            present.append(0.0)
            continue
        h = np.asarray(h, np.float32)
        b = h.copy()
        b[:, :2] = (h[:, :2] - origin) / scale
        b[:, 2] = h[:, 2] / scale
        rel = h - h[0]                       # relative to wrist
        size = float(np.linalg.norm(rel[:, :2], axis=1).max())
        rel = rel / max(size, 1e-4)
        body_hands.append(b)
        shape_hands.append(rel)
        present.append(1.0)

    vec = np.concatenate([
        pose_f,
        body_hands[0].reshape(-1), body_hands[1].reshape(-1),
        shape_hands[0].reshape(-1), shape_hands[1].reshape(-1),
        np.array(present, np.float32),
    ]).astype(np.float32)
    assert vec.shape[0] == FEATURE_DIM
    return vec


def hands_visible(seq_or_frame: np.ndarray) -> np.ndarray:
    """Presence of any hand per frame. Accepts (D,) or (T, D)."""
    a = np.atleast_2d(seq_or_frame)
    return (a[:, -2] + a[:, -1]) > 0


def resample(seq: np.ndarray, t_out: int = 32) -> np.ndarray:
    """Linearly resample a (T, D) sequence to (t_out, D). Makes speed irrelevant."""
    t_in = seq.shape[0]
    if t_in == t_out:
        return seq.astype(np.float32)
    if t_in == 1:
        return np.repeat(seq, t_out, axis=0).astype(np.float32)
    x_old = np.linspace(0.0, 1.0, t_in)
    x_new = np.linspace(0.0, 1.0, t_out)
    out = np.empty((t_out, seq.shape[1]), np.float32)
    for d in range(seq.shape[1]):
        out[:, d] = np.interp(x_new, x_old, seq[:, d])
    return out


def add_deltas(seq: np.ndarray) -> np.ndarray:
    """Append frame-to-frame motion of the body-frame hand coordinates.

    Motion carries a lot of the meaning in signs. Returns (T, D + 126).
    """
    hand_slice = slice(14, 14 + 126)
    d = np.zeros((seq.shape[0], 126), np.float32)
    d[1:] = seq[1:, hand_slice] - seq[:-1, hand_slice]
    return np.concatenate([seq, d], axis=1)


def mirror(seq: np.ndarray) -> np.ndarray:
    """Left/right flip of a feature sequence (augmentation for left-handed signers).

    Flips x of pose and hands and swaps the two hand slots.
    """
    s = seq.copy()
    P = len(POSE_IDX) * 2
    # pose x coords are even columns in the first P columns
    s[:, 0:P:2] *= -1
    pose_swap = {1: 2, 3: 4, 5: 6}  # shoulder/elbow/wrist pairs (index in POSE_IDX)
    for a, b in pose_swap.items():
        ia, ib = a * 2, b * 2
        s[:, [ia, ia + 1, ib, ib + 1]] = s[:, [ib, ib + 1, ia, ia + 1]]
    hs = 21 * 3
    b0, b1 = P, P + hs
    r0, r1 = P + 2 * hs, P + 3 * hs
    for (o0, o1) in ((b0, b1), (r0, r1)):
        h0 = s[:, o0:o0 + hs].copy()
        h1 = s[:, o1:o1 + hs].copy()
        h0x = h0.reshape(-1, 21, 3); h1x = h1.reshape(-1, 21, 3)
        h0x[:, :, 0] *= -1; h1x[:, :, 0] *= -1
        s[:, o0:o0 + hs] = h1x.reshape(-1, hs)
        s[:, o1:o1 + hs] = h0x.reshape(-1, hs)
    s[:, -2], s[:, -1] = seq[:, -1].copy(), seq[:, -2].copy()
    return s
