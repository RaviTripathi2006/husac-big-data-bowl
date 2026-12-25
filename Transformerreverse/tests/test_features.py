"""Synthetic-data tests for the shared preprocessing. No real data is read."""
import numpy as np
import pytest

from src import config as C
from src import features as F


def synth_route(theta=0.3, stance=12, n=70, start=(30.0, 20.0), break_at=15, break_turn=0.8, noise=0.003, seed=0,
                v0=0.0):
    """Stand still for `stance` frames (or creep at v0), accelerate to 8 yd/s, break `break_turn` rad later."""
    rng = np.random.default_rng(seed)
    speed = np.full(n, v0)
    for i in range(stance, n):
        speed[i] = min(8.0, v0 + 0.45 * (i - stance + 1))
    head = np.where(np.arange(n) < stance + break_at, theta, theta + break_turn)
    step = speed[:, None] * C.DT * np.stack([np.cos(head), np.sin(head)], 1)
    xy = np.asarray(start) + np.cumsum(step, 0) + rng.normal(0, noise, (n, 2))
    t = np.arange(n) * 100.0
    return xy, t


def _rotate(xy, phi, about=(0.0, 0.0)):
    c, s = np.cos(phi), np.sin(phi)
    return (xy - about) @ np.array([[c, -s], [s, c]]).T + about


def test_onset_found_at_end_of_stance():
    xy, t = synth_route(stance=12)
    info = F.analyze(xy, t, 0, len(xy) - 1)
    assert info["drop_reason"] is None
    assert abs(info["onset"] - 11) <= 2
    assert info["length"] == C.WINDOW


def test_rotation_and_translation_invariance():
    xy, t = synth_route()
    info = F.analyze(xy, t, 0, len(xy) - 1)
    a = F.make_example(xy, info["onset"])
    xy2 = _rotate(xy, 2.1, about=(50, 10)) + np.array([7.0, -3.0])
    info2 = F.analyze(xy2, t, 0, len(xy2) - 1)
    assert info2["onset"] == info["onset"]
    b = F.make_example(xy2, info2["onset"])
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_canonical_frame_points_release_along_plus_x():
    xy, t = synth_route(theta=-2.5)
    info = F.analyze(xy, t, 0, len(xy) - 1)
    f = F.make_example(xy, info["onset"])
    k = C.ROT_FRAMES
    assert f[k, 0] > 0.5 and abs(f[k, 1]) < 1e-6
    assert np.allclose(f[0, :2], 0.0)


def test_mirror_flag_equals_reflected_input():
    xy, t = synth_route()
    onset = F.analyze(xy, t, 0, len(xy) - 1)["onset"]
    reflected = xy * np.array([1.0, -1.0])
    np.testing.assert_allclose(F.make_example(reflected, onset), F.make_example(xy, onset, mirror=True), atol=1e-6)


def test_gap_is_dropped():
    xy, t = synth_route()
    keep = np.r_[0:30, 31:len(xy)]
    assert F.analyze(xy[keep], t[keep], 0, len(keep) - 1)["drop_reason"] == "gap_or_short"


def test_already_running_is_dropped_but_creeping_uses_fallback():
    xy, t = synth_route(stance=0, v0=3.5)
    assert F.analyze(xy, t, 0, len(xy) - 1)["drop_reason"] in {"no_rest_before_release", "no_release"}
    xy, t = synth_route(stance=12, v0=1.0)  # creeping at 1.0 yd/s: no frame < 0.75 -> last frame < 1.5
    info = F.analyze(xy, t, 0, len(xy) - 1)
    assert info["drop_reason"] is None and 10 <= info["onset"] <= 13  # at the release, not the start of the creep


def test_augmented_examples_are_valid():
    xy, t = synth_route()
    onset = F.analyze(xy, t, 0, len(xy) - 1)["onset"]
    rng = np.random.default_rng(1)
    for _ in range(50):
        f = F.make_example(xy, onset, rng=rng, augment=True)
        assert f is not None and f.shape[1] == C.N_FEAT
        assert C.AUG_MIN_LEN <= len(f) <= C.WINDOW and np.isfinite(f).all()


def test_quantization_grid():
    q = np.round(np.array([10.01, 52.7349]) / C.QUANT_STEP) * C.QUANT_STEP
    assert np.allclose(q * 30, np.round(q * 30))


def test_kinematic_summary():
    xy, t = synth_route()
    onset = F.analyze(xy, t, 0, len(xy) - 1)["onset"]
    k = F.kinematic_summary(F.make_example(xy, onset))
    assert k.shape == (len(F.KIN_NAMES),)
    assert 7.0 < k[0] < 8.6  # max speed near the synthetic 8 yd/s


@pytest.mark.parametrize("theta", [0.0, 1.0, np.pi, -2.0])
def test_release_angle_matches_direction(theta):
    xy, t = synth_route(theta=theta)
    ang = F.analyze(xy, t, 0, len(xy) - 1)["release_angle"]
    assert np.cos(ang - theta) > 0.95


def test_jerk_features_invariance_and_mirror():
    xy, t = synth_route()
    onset = F.analyze(xy, t, 0, len(xy) - 1)["onset"]
    a = F.make_example(xy, onset, jerk=True)
    assert a.shape == (C.WINDOW, C.N_FEAT_JERK) and np.isfinite(a).all()
    xy2 = _rotate(xy, 1.7, about=(20, -5)) + np.array([-4.0, 9.0])
    onset2 = F.analyze(xy2, t, 0, len(xy2) - 1)["onset"]
    np.testing.assert_allclose(a, F.make_example(xy2, onset2, jerk=True), atol=1e-5)
    reflected = xy * np.array([1.0, -1.0])
    np.testing.assert_allclose(F.make_example(reflected, onset, jerk=True),
                               F.make_example(xy, onset, mirror=True, jerk=True), atol=1e-5)
