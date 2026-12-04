"""v7 failure-study tests (25 Nov 2026): v7/scripts/study_failures_v7.py

  1. pure geometry: pad frame, place in the picture, pad_pixel == Camera.project and has
     NO side effect on the camera (project() rewrites the axes used by marker reading)
  2. the probe does not change a flight: the same teacher flights with and without the probe
     end the same way, at the same decision, with the same impact
  3. landing events: a drop landing has a cut (by drop) and a fall onto the top; a teacher
     that never drops and sinks onto the pad is cut by the touch detector (touch, then cut)
  4. a dive into the ground/pad side has an in-flight crash event with the step before it
     (lost dives have no crash event, but a 'left the picture' reason)
  5. end to end with an UNTRAINED student: a dev file from eval_student_v7, then the study on
     the same flights: 2/2 match, all files written, --summary-only re-reads them
Seeds: sandbox seeds 31000+ (never dev or final seeds), except test 5 (dev seeds, untrained net,
as test_s3c_eval).
Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -s v7/tests/test_s5f_study.py
(sandbox: about 3 to 4 minutes)
"""
import json
import os

import numpy as np
import pytest
import torch

from v6_drop.learn.student import Student
from v7.config import make_env, make_teacher
from v7.envs import s500
from v7.envs.platform_v7 import PAD_TOP_Z
from v7.scripts import eval_student_v7 as EV
from v7.scripts import study_failures_v7 as SF


class TeacherPolicy:
    """The view teacher behind the student's act() interface (tests only). no_drop=True: it
    never drops and sinks onto the pad from 0.1 m, so the touch detector cuts the motors."""

    def __init__(self, env, no_drop=False):
        self.env, self.t, self.no_drop = env, make_teacher("view"), no_drop

    def act(self, obs, hc, device):
        if hc is None:
            self.t.reset()
        a, _ = self.t.act(self.env)
        if self.no_drop:                       # never drop; below 0.1 m sink slowly onto the pad
            a = dict(a, drop=0)
            w = self.env.world
            s = w.true_state()
            if s500.lowest_z(s["R"], s["pos"]) - PAD_TOP_Z < 0.1:
                move = np.array(a["move"], np.float32)
                move[2] = -0.15 / self.env.act_scale[2]
                a["move"] = move
        return a, 1, float(a["drop"])


class Dive:
    """Flies straight down at full speed: hits the ground or the pad's side or top."""

    def act(self, obs, hc, device):
        return {"move": np.array([0.0, 0.0, -1.0, 0.0], np.float32), "drop": 0}, 1, 0.0


def plain_fly(env, pol, mode, seed):
    obs, _ = env.reset(seed=seed, options=dict(mode=mode))
    hc = None
    while True:
        act, hc, _ = pol.act(obs, hc, "cpu")
        obs, _, term, trunc, info = env.step(act)
        if term or trunc:
            td = info.get("touchdown") or {}
            return info["outcome"], info["t"], td.get("reason"), td.get("impact")


@pytest.fixture()
def env():
    e = make_env(student_rules=True, renderer="egl", seed=7, gimbal_schedule="h3to6")
    yield e
    e.close()


def test_geometry(env):
    assert SF.to_pad([1.0, 0.0], np.pi / 2) == pytest.approx((0.0, -1.0), abs=1e-12)
    assert SF.to_pad([0.0, 2.0], 0.0) == pytest.approx((0.0, 2.0))
    assert SF.where_in_picture(10, 10, 5, 512, 320, True) == "seen"
    assert SF.where_in_picture(None, None, -1, 512, 320, False) == "behind"
    assert SF.where_in_picture(100, -5, 5, 512, 320, False) == "top"
    assert SF.where_in_picture(100, 400, 5, 512, 320, False) == "bottom"
    assert SF.where_in_picture(-3, 100, 5, 512, 320, False) == "left"
    assert SF.where_in_picture(600, 100, 5, 512, 320, False) == "right"
    assert SF.where_in_picture(200, 100, 5, 512, 320, False) == "inside_not_read"
    env.reset(seed=31000, options=dict(mode="straight"))
    w = env.world
    s = w.true_state()
    before = (w.cam.axis_b.copy(), w.cam.up_b.copy())
    R = s["R"] @ np.array([[np.cos(0.2), -np.sin(0.2), 0], [np.sin(0.2), np.cos(0.2), 0], [0, 0, 1]])
    u, v, z = SF.pad_pixel(w.cam, R, s["pos"], s["pad_center"])
    assert np.allclose(w.cam.axis_b, before[0]) and np.allclose(w.cam.up_b, before[1])
    uv, zz = w.cam.project(s["pad_center"], R, s["pos"])
    assert (u, v, z) == pytest.approx((uv[0, 0], uv[0, 1], zz[0]), abs=1e-9)


def test_probe_changes_nothing_and_landing_events(env):
    for no_drop, mode, seed in ((False, "straight", 31000), (False, "wave", 31002),
                                (True, "straight", 31000)):
        pol = TeacherPolicy(env, no_drop=no_drop)
        ref = plain_fly(env, pol, mode, seed)
        row = SF.fly(env, pol, mode, seed, "cpu")
        print(f"\n[study] teacher no_drop={no_drop} {mode} {seed}: plain {ref}, study "
              f"{row['outcome']} t={row['t']} by {row['landed_by']} impact {row['impact']}")
        assert (row["outcome"], row["t"], row["landed_by"]) == ref[:3]
        assert row["impact"] == pytest.approx(ref[3])
        assert env.world.step_hook is None and env.world.frame_hook is None
        assert "_touchdown_phase" not in vars(env.world)
        assert row["cut_by"] == row["landed_by"]
        for k in ("cut_along", "cut_across", "cut_v_along", "cut_v_across", "cut_vz", "cut_tilt",
                  "cut_pad_a", "cut_pad_w", "cut_phase", "cut_feet", "rest_along", "last_seen"):
            assert k in row, k
        if no_drop:
            assert row["landed_by"] == "touch_detect" and row["touched_before_cut"]
            assert row["touch_feet"] < 0.01 and "touch_pre_vz" in row
            assert row["touch_k"] < row["cut_k"]
        else:
            assert row["landed_by"] == "drop" and row["fall_kind"] == "top"
            assert row["cut_feet"] > row["fall_feet"]
            assert abs(row["last_cam_v_rel"] - row["last_true_v_rel"]) < 0.3


def test_in_flight_crash_event(env):
    """Dives until one hits the ground or the pad's side (a fast pad just drives away: lost)."""
    kinds = set()
    for seed in range(31000, 31012):
        row = SF.fly(env, Dive(), "straight", seed, "cpu")
        print(f"\n[study] dive {seed}: {row['outcome']} end {row.get('end_kind')} "
              f"pre vz {row.get('end_pre_vz')}")
        if row["outcome"] in ("crash_ground", "crash_platform"):
            assert row["end_kind"] == row["outcome"] and "cut_by" not in row
            assert row["end_pre_vz"] < -0.3 and row["end_pre_k"] == row["end_k"] - 1
            kinds.add(row["outcome"])
            if len(kinds) == 2:
                break
        elif row["outcome"] == "lost":
            assert "end_kind" not in row and row["left_by"] is not None
        else:
            assert "touch_along" in row or "cut_along" in row
    assert kinds, "no in-flight crash in 12 dives"


def test_end_to_end(tmp_path):
    torch.manual_seed(0)
    ck = tmp_path / "untrained.pt"
    torch.save(dict(model=Student(256).state_dict(), size=256), ck)
    common = ["--ckpt", str(ck), "--n", "2", "--paths", "straight", "--workers", "1",
              "--device", "cpu", "--gimbal-schedule", "h3to6"]
    dev = EV.main(common)
    rows = SF.main(common)
    base = tmp_path / "study_untrained_2_gh3to6"
    for ext in (".jsonl", ".csv", ".txt", ".png"):
        assert os.path.exists(str(base) + ext), ext
    assert [(r["outcome"], r["t"]) for r in rows] == [(r["outcome"], r["t"]) for r in dev]
    assert all(r["dev_match"] for r in rows)
    txt = open(str(base) + ".txt").read()
    print("\n" + txt)
    assert "2/2 flights match" in txt and "4) LOST and TIMEOUT" in txt
    again = SF.main(common + ["--summary-only"])
    assert [json.dumps(r, sort_keys=True) for r in again] == \
           [json.dumps(json.loads(json.dumps(r)), sort_keys=True) for r in rows]
