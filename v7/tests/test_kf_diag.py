"""v7 Step 1 (6 Dec 2026): PadKF + the diagnostic script.

  1. PadKF on a made-up flight: pad drives at 7 m/s and turns, the drone flies its own way 3 to
     4 m away; noisy readings at 10 Hz -> relative speed error median under 0.25 m/s after 2 s
  2. no reading: age grows, prediction continues; a wrong reading 5 m off is rejected
  3. the diagnostic runs end to end (tiny renderer, untrained student, 1 flight) and writes
     its txt and csv

Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -s v7/tests/test_kf_diag.py
"""
import numpy as np
import pytest
import torch

from v7.envs.pad_kf_v7 import PadKF


class M:
    ok, confident = True, True

    def __init__(self, p):
        self.p_body = p


def yawR(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def simulate(kf, steps=60, drop=(), outlier_at=None, seed=0):
    rng = np.random.default_rng(seed)
    pad, drone = np.zeros(3), np.array([-4.0, 1.0, 3.0])
    psi, errs, outs = 0.0, [], []
    for k in range(steps):
        t = k * 0.1
        psi = 0.15 * t
        u = 7.0 * np.array([np.cos(psi), np.sin(psi), 0.0])
        v = u + np.array([0.8 * np.cos(t), -0.5, -0.3])            # drone: close to the pad's speed
        pad = pad + u * 0.1
        drone = drone + v * 0.1
        R = yawR(psi + 0.1)
        r = pad - drone
        z = R.T @ r + rng.normal(0, 0.03 + 0.02 * np.linalg.norm(r), 3)
        if outlier_at == k:
            z = z + np.array([5.0, 0, 0])
        meas = None if k in drop else M(z)
        o = kf.step(R, v, meas)
        outs.append(o)
        if o["rel_vel_body"] is not None and t >= 2.0:
            errs.append(np.linalg.norm((o["rel_vel_body"] - R.T @ (u - v))[:2]))
    return errs, outs


def test_1_tracks():
    errs, _ = simulate(PadKF())
    print(f"\n  relative speed error after 2 s: median {np.median(errs):.3f}, max {np.max(errs):.3f} m/s")
    assert np.median(errs) < 0.25 and np.max(errs) < 0.6


def test_2_gaps_and_outliers():
    kf = PadKF()
    _, outs = simulate(kf, steps=40, drop=set(range(25, 35)), outlier_at=20)
    assert outs[30]["age_s"] == pytest.approx(0.6, abs=1e-9) and outs[30]["rel_vel_body"] is not None
    assert outs[36]["age_s"] == 0.0 and kf.n_rej >= 1
    kf2 = PadKF()
    o = kf2.step(np.eye(3), np.zeros(3), None)
    assert o["rel_pos_body"] is None and o["age_s"] == np.inf


def test_3_diag_runs(tmp_path):
    from v6_drop.learn.student import Student
    from v7.scripts import diag_kf_v7 as D
    ck = tmp_path / "s.pt"
    torch.manual_seed(0)
    torch.save(dict(model=Student(256).state_dict(), size=256, setup="rbz"), ck)
    fl = D.main(["--ckpt", str(ck), "--setup", "rbz", "--n", "1", "--paths", "straight",
                 "--renderer", "tiny", "--device", "cpu", "--out", str(tmp_path / "k")])
    assert len(fl) == 1
    txt = open(tmp_path / "k.txt").read()
    assert "before the first contact" in txt and (tmp_path / "k.csv").exists()
