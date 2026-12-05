"""v7 F1 tests (25 Nov 2026): the blind-climb rule (v7/envs/blind_climb_v7.py) and the
--blind-climb option of eval_student_v7.

  1. rule logic on a fake env: acts on the 5th blind decision (0.5 s), only after a LOW last
     reading (< 1 m); climb 1 m/s, no drop, vx vy yaw kept; stops when the pad is read again
     or at 3 m (height = last reading + own vertical speed x 0.1 s); counts in report()
  2. in the simulator: the teacher brings the drone low over the pad, then the drone stops
     dead and the pad drives away. Without the rule the drone stays low and blind; with the
     rule it climbs to about 3 m (true skid height), and the rule switched on
  3. eval_student_v7: without --blind-climb the records and file names are exactly as before
     (no new fields); with it the files end in _bc and the records have the climb fields
Seeds: sandbox seeds 31000+ (test 3: dev seeds, untrained net, as test_s3c_eval).
Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -s v7/tests/test_f1_blind_climb.py
(sandbox: about 2 minutes)
"""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from v6_drop.learn.student import Student
from v7.config import make_env, make_teacher
from v7.envs import s500
from v7.envs.blind_climb_v7 import BlindClimb
from v7.envs.platform_v7 import PAD_TOP_Z
from v7.scripts import eval_student_v7 as EV


class FakeEnv:
    """last_meas, cam_feet, own and act_scale: the only things the rule reads."""

    def __init__(self):
        self.act_scale = np.array([10.0, 10.0, 1.0, np.radians(60)])
        self.feet = 0.5
        self.vz = 0.0
        self.last_meas = None

    def see(self, feet):
        self.feet = feet
        self.last_meas = SimpleNamespace(ok=True, confident=True)

    def blind(self):
        self.last_meas = SimpleNamespace(ok=False, confident=False)

    def cam_feet(self, m):
        return self.feet

    def own(self):
        return np.eye(3), np.array([0.0, 0.0, self.vz])


def act(drop=1):
    return {"move": np.array([0.3, -0.2, -0.5, 0.1], np.float32), "drop": drop}


def test_rule_logic():
    env, r = FakeEnv(), BlindClimb()
    env.see(0.4)
    a = act()
    assert r(env, a) is a                                   # seen: unchanged (same object)
    env.blind()
    for i in range(4):                                      # blind 0.1 .. 0.4 s: unchanged
        assert r(env, a) is a
    out = r(env, a)                                         # 0.5 s: climb
    assert r.active and out is not a
    assert out["drop"] == 0 and out["move"][2] == pytest.approx(1.0)
    assert np.allclose(out["move"][[0, 1, 3]], a["move"][[0, 1, 3]])
    assert a["move"][2] == pytest.approx(-0.5) and a["drop"] == 1      # caller's action untouched
    env.vz = 1.0                                            # climbing 1 m/s: +0.1 m per decision
    n = 0
    while r.active:
        r(env, a)
        n += 1
        assert n < 100
    assert r.feet_est >= 3.0 and r.feet_est == pytest.approx(0.4 + 0.1 * n, abs=1e-6)
    rep = r.report()
    assert rep["climb_on"] == 1 and rep["climb_steps"] == n and rep["climb_drop_blocked"] == n
    assert r(env, a) is a                                   # at 3 m: no new start
    env.see(0.6)                                            # read again -> off; blind again -> on
    r(env, a)
    env.vz = 0.0
    env.blind()
    for _ in range(5):
        out = r(env, a)
    assert r.active and r.report()["climb_on"] == 2
    env.see(0.6)
    assert r(env, a) is a and not r.active                  # seen -> off at once

    r2 = BlindClimb()                                       # last reading HIGH (1.5 m): never
    env.see(1.5)
    r2(env, a)
    env.blind()
    for _ in range(20):
        assert r2(env, a) is a
    r3 = BlindClimb()                                       # never read at all: never
    for _ in range(20):
        assert r3(env, a) is a
    r.reset()
    assert r.report() == dict(climb_on=0, climb_steps=0, climb_drop_blocked=0)


def low_then_stop(env, rule, seed=31000, pad_speed=3.0, n_after=60):
    """Teacher until the skids are below 0.4 m, then 'stop dead' (vx = vy = 0) so the pad
    drives away. Returns (true skid heights after the stop, outcome or None, rule)."""
    t = make_teacher("view")
    obs, _ = env.reset(seed=seed, options=dict(mode="straight", pad_speed=pad_speed))
    t.reset()
    if rule is not None:
        rule.reset()
    stopped, heights = False, []
    for _ in range(600):
        s = env.world.true_state()
        feet = s500.lowest_z(s["R"], s["pos"]) - PAD_TOP_Z
        if not stopped:
            a, _ = t.act(env)
            a = dict(a, drop=0)
            if feet < 0.4:
                stopped = True
        if stopped:
            a = {"move": np.array([0.0, 0.0, 0.0, 0.0], np.float32), "drop": 0}
            heights.append(feet)
            if len(heights) > n_after:
                return heights, None
        if rule is not None:
            a = rule(env, a)
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            return heights, info["outcome"]
    return heights, None


def test_in_simulator():
    env = make_env(student_rules=True, renderer="egl", seed=7, gimbal_schedule="h3to6")
    try:
        h0, end0 = low_then_stop(env, None)
        rule = BlindClimb()
        h1, end1 = low_then_stop(env, rule)
    finally:
        env.close()
    print(f"\n[F1] no rule: end {end0}, skid height after the stop max {max(h0):.2f} m; "
          f"rule: end {end1}, max {max(h1):.2f} m, last {h1[-1]:.2f} m, {rule.report()}")
    assert len(h0) > 20 and max(h0) < 0.6                    # stays low (and blind)
    assert rule.report()["climb_on"] >= 1
    assert 3.0 < max(h1) < 4.0          # climbed to 3 m (rule off), then ~0.5 m more while vz slows
    s = rule.feet_est                    # estimate vs truth after ~4 s blind: a few cm
    assert abs(s - h1[-1]) < 0.15, (s, h1[-1])


def test_eval_option(tmp_path):
    torch.manual_seed(0)
    ck = tmp_path / "untrained.pt"
    torch.save(dict(model=Student(256).state_dict(), size=256), ck)
    common = ["--ckpt", str(ck), "--n", "1", "--paths", "straight", "--workers", "1", "--device", "cpu"]
    old = EV.main(common)
    keys = {"mode", "seed", "outcome", "t", "landed_by", "impact", "pad_v_start", "pad_v_mean",
            "pad_v_max", "presses", "blocks", "p_drop_max", "seen",
            "first", "first_s", "touch_imp", "shin_ok", "shin_soft",       # A1 (4 Dec): 5 new fields
            "h0", "yaw0", "d0", "tries", "d_end", "h_end", "blind_end_s"}  # Check 2 (5 Dec)
    assert set(old[0]) == keys
    assert os.path.exists(tmp_path / "dev_untrained_1.jsonl")
    new = EV.main(common + ["--blind-climb"])
    assert set(new[0]) == keys | {"climb_on", "climb_steps", "climb_drop_blocked"}
    assert os.path.exists(tmp_path / "dev_untrained_1_bc.jsonl")
    txt = open(tmp_path / "dev_untrained_1_bc.txt").read()
    assert "blind-climb rule: on in" in txt and "blind-climb rule" in txt.splitlines()[0]
    print(f"\n[F1] untrained: without {old[0]['outcome']} t={old[0]['t']}; with {new[0]['outcome']} "
          f"t={new[0]['t']} {dict((k, new[0][k]) for k in ('climb_on', 'climb_steps'))}")
