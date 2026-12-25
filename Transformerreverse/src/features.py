"""Shared route preprocessing (idea.md §5.1).

The SAME functions turn a game route and a combine rep into model input. Provided s/a/dis/dir/o
columns are never used: every kinematic quantity is derived from x, y here.
"""
import numpy as np
from scipy.signal import savgol_filter

from . import config as C

FEATURE_NAMES = ("x", "y", "vx", "vy", "speed", "a_tan", "a_norm", "turn_rate", "head_x", "head_y", "t")
FEATURE_NAMES_JERK = FEATURE_NAMES + ("j_tan", "j_norm", "curv")
KIN_NAMES = ("max_speed", "t_to_5ydps", "max_decel", "max_lat_acc", "speed_1s", "speed_2s", "speed_end", "path_len")


def is_uniform_10hz(t_ms):
    d = np.diff(np.asarray(t_ms, dtype=np.float64))
    return d.size > 0 and bool(np.all(np.abs(d - 1000.0 * C.DT) <= C.DT_TOL_MS))


def smooth(xy):
    """Savitzky-Golay fit of raw positions -> (pos, vel, acc), each (n, 2), yards / s units."""
    xy = np.asarray(xy, dtype=np.float64)
    kw = dict(window_length=C.SG_WINDOW, polyorder=C.SG_POLY, axis=0, mode="interp")
    pos = savgol_filter(xy, deriv=0, **kw)
    vel = savgol_filter(xy, deriv=1, delta=C.DT, **kw)
    acc = savgol_filter(xy, deriv=2, delta=C.DT, **kw)
    return pos, vel, acc


def smooth_jerk(xy):
    """Savitzky-Golay (window=7, poly=3) fit -> (pos, vel, acc, jerk), each (n, 2), yards / s^k units."""
    xy = np.asarray(xy, dtype=np.float64)
    w = min(C.SG_JERK_WINDOW, len(xy) if len(xy) % 2 == 1 else len(xy) - 1)
    p = min(C.SG_JERK_POLY, w - 1)
    kw = dict(window_length=w, polyorder=p, axis=0, mode="interp")
    pos = savgol_filter(xy, deriv=0, **kw)
    vel = savgol_filter(xy, deriv=1, delta=C.DT, **kw)
    acc = savgol_filter(xy, deriv=2, delta=C.DT, **kw)
    jerk = savgol_filter(xy, deriv=3, delta=C.DT, **kw) if p >= 3 else np.zeros_like(xy)
    return pos, vel, acc, jerk


def find_onset(speed, search_start, search_end):
    """Return (onset_index, None) or (None, drop_reason).

    release = first i in [search_start, search_end] with speed >= RELEASE_SPEED for RELEASE_FRAMES frames.
    onset   = last frame in [search_start, release) with speed < STILL_SPEED; if none (a creeping
              start), the last such frame with speed < ONSET_FALLBACK_SPEED.
    """
    n = len(speed)
    lo = max(int(search_start), 0)
    hi = min(int(search_end), n - C.RELEASE_FRAMES)
    fast = speed >= C.RELEASE_SPEED
    release = None
    for i in range(lo, hi + 1):
        if fast[i:i + C.RELEASE_FRAMES].all():
            release = i
            break
    if release is None:
        return None, "no_release"
    if release == lo:
        return None, "no_rest_before_release"
    pre = speed[lo:release]
    for threshold in (C.STILL_SPEED, C.ONSET_FALLBACK_SPEED):
        below = np.flatnonzero(pre < threshold)
        if below.size:
            return lo + int(below[-1]), None
    return None, "no_rest_before_release"


def analyze(xy, t_ms, search_start, search_end):
    """Deterministic pass used when building datasets: where the route starts and whether it is usable."""
    xy = np.asarray(xy, dtype=np.float64)
    n = len(xy)
    if n < max(C.SG_WINDOW, C.MIN_LEN) or not is_uniform_10hz(t_ms):
        return {"drop_reason": "gap_or_short"}
    pos, vel, _ = smooth(xy)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    onset, reason = find_onset(speed, search_start, search_end)
    if onset is None:
        return {"drop_reason": reason}
    length = min(C.WINDOW, n - onset)
    if length < C.MIN_LEN:
        return {"drop_reason": "too_short"}
    d = pos[onset + min(C.ROT_FRAMES, length - 1)] - pos[onset]
    if np.hypot(d[0], d[1]) < C.MIN_ROT_DISP:
        return {"drop_reason": "no_displacement"}
    return {
        "drop_reason": None,
        "onset": int(onset),
        "length": int(length),
        "release_angle": float(np.arctan2(d[1], d[0])),  # in the source's own field coordinates
        "max_speed": float(speed[onset:onset + length].max()),
    }


def window_features(pos, vel, acc, onset, length, mirror=False, extra_rot=0.0):
    """Canonicalize one window and build the (length, 11) feature matrix. None if not rotatable."""
    o, L = int(onset), int(length)
    p = pos[o:o + L] - pos[o]
    d = p[min(C.ROT_FRAMES, L - 1)]
    if np.hypot(d[0], d[1]) < C.MIN_ROT_DISP:
        return None
    th = np.arctan2(d[1], d[0]) + extra_rot
    c, s = np.cos(th), np.sin(th)
    rot = np.array([[c, s], [-s, c]])  # rotates by -th: release direction -> +x
    p = p @ rot.T
    v = vel[o:o + L] @ rot.T
    a = acc[o:o + L] @ rot.T
    if mirror:
        p[:, 1] *= -1
        v[:, 1] *= -1
        a[:, 1] *= -1
    sp = np.hypot(v[:, 0], v[:, 1])
    den = np.maximum(sp, C.SPEED_FLOOR)
    a_tan = (v[:, 0] * a[:, 0] + v[:, 1] * a[:, 1]) / den
    a_norm = (v[:, 0] * a[:, 1] - v[:, 1] * a[:, 0]) / den
    turn = np.clip(a_norm / np.maximum(sp, C.TURN_SPEED_FLOOR), -C.TURN_CLIP, C.TURN_CLIP)
    t = np.arange(L) * C.DT
    feats = np.stack([p[:, 0], p[:, 1], v[:, 0], v[:, 1], sp, a_tan, a_norm, turn, v[:, 0] / den, v[:, 1] / den, t], 1)
    return feats.astype(np.float32)


def window_features_jerk(pos, vel, acc, jerk, onset, length, mirror=False, extra_rot=0.0):
    """Canonicalize one window and build the (length, 14) feature matrix with jerk and curvature."""
    o, L = int(onset), int(length)
    p = pos[o:o + L] - pos[o]
    d = p[min(C.ROT_FRAMES, L - 1)]
    if np.hypot(d[0], d[1]) < C.MIN_ROT_DISP:
        return None
    th = np.arctan2(d[1], d[0]) + extra_rot
    c, s = np.cos(th), np.sin(th)
    rot = np.array([[c, s], [-s, c]])
    p = p @ rot.T
    v = vel[o:o + L] @ rot.T
    a = acc[o:o + L] @ rot.T
    j = jerk[o:o + L] @ rot.T
    if mirror:
        p[:, 1] *= -1
        v[:, 1] *= -1
        a[:, 1] *= -1
        j[:, 1] *= -1
    sp = np.hypot(v[:, 0], v[:, 1])
    den = np.maximum(sp, C.SPEED_FLOOR)
    a_tan = (v[:, 0] * a[:, 0] + v[:, 1] * a[:, 1]) / den
    a_norm = (v[:, 0] * a[:, 1] - v[:, 1] * a[:, 0]) / den
    j_tan = np.clip((v[:, 0] * j[:, 0] + v[:, 1] * j[:, 1]) / den, -C.JERK_CLIP, C.JERK_CLIP)
    j_norm = np.clip((v[:, 0] * j[:, 1] - v[:, 1] * j[:, 0]) / den, -C.JERK_CLIP, C.JERK_CLIP)
    turn = np.clip(a_norm / np.maximum(sp, C.TURN_SPEED_FLOOR), -C.TURN_CLIP, C.TURN_CLIP)
    curv = np.clip(a_norm / np.maximum(sp * sp, 1.0), -C.CURV_CLIP, C.CURV_CLIP)
    t = np.arange(L) * C.DT
    feats = np.stack([p[:, 0], p[:, 1], v[:, 0], v[:, 1], sp, a_tan, a_norm, turn,
                      v[:, 0] / den, v[:, 1] / den, t, j_tan, j_norm, curv], 1)
    return feats.astype(np.float32)


def make_example(xy, onset, rng=None, augment=False, mirror=False, jerk=False):
    """Raw positions + deterministic onset -> features. augment=True applies the §5.1 training augmentations."""
    xy = np.asarray(xy, dtype=np.float64)
    n = len(xy)
    o = int(onset)
    L = min(C.WINDOW, n - o)
    rot = 0.0
    if augment:
        xy = xy + rng.normal(0.0, C.AUG_POS_NOISE, xy.shape)
        if rng.random() < C.AUG_QUANT_P:
            xy = np.round(xy / C.QUANT_STEP) * C.QUANT_STEP
        o = int(np.clip(o + rng.integers(-C.AUG_ONSET_JITTER, C.AUG_ONSET_JITTER + 1), 0, max(n - C.MIN_LEN, 0)))
        L = int(min(rng.integers(C.AUG_MIN_LEN, C.WINDOW + 1), n - o))
        mirror = bool(rng.random() < C.AUG_MIRROR_P)
        rot = float(np.deg2rad(rng.uniform(-C.AUG_ROT_DEG, C.AUG_ROT_DEG)))
    if jerk:
        pos, vel, acc, jk = smooth_jerk(xy)
        return window_features_jerk(pos, vel, acc, jk, o, L, mirror=mirror, extra_rot=rot)
    pos, vel, acc = smooth(xy)
    return window_features(pos, vel, acc, o, L, mirror=mirror, extra_rot=rot)


def kinematic_summary(feat):
    """S4 baseline: 8 hand-crafted numbers from one (unstandardized, unmirrored) feature window."""
    sp, at, an = feat[:, 4], feat[:, 5], feat[:, 6]
    L = len(sp)
    hit = np.flatnonzero(sp >= 5.0)
    t5 = hit[0] * C.DT if hit.size else L * C.DT
    return np.array([sp.max(), t5, -at.min(), np.abs(an).max(),
                     sp[min(10, L - 1)], sp[min(20, L - 1)], sp[L - 1], sp.sum() * C.DT], dtype=np.float32)
