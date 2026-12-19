"""V8-0 tests: the V8 teacher (v8/experts/teacher_v8.py) and its config names.

Run:  PYTHONPATH=$PWD PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q v8/tests/test_v8_0_teacher.py
Headless flights only (fast); the full rendered check is V8-1 (eval_student_v7 --teacher ...).
"""
import numpy as np
import pytest

from v8.experts.teacher_v8 import MAP_D, MAP_H, TeacherV8, V7_COMPAT, V8_DEFAULTS


def headless_env():
    from v7.envs.landing_env_v7 import LandingEnvV7
    return LandingEnvV7(renderer="egl", seed=7, rate_xy=0.5, v_max=9.0, pitch_deg=60.0, headless=True,
                        lens_deg=120.0, cam_size=(640, 400), lens_schedule="z120to90")


def test_reading_map_table():
    assert len(MAP_D) == len(MAP_H)
    assert all(b >= a for a, b in zip(MAP_H, MAP_H[1:])), "needed height must not fall with distance"
    t = TeacherV8()
    assert t.h_needed(1.0) == 0.0                       # inside the view-rule distance
    assert t.h_needed(8.0) == pytest.approx(5.0)
    assert t.h_needed(30.0) == pytest.approx(6.0)       # cap h_max


def test_acc_constant_inverts_inner_loop():
    c = V8_DEFAULTS["acc"][0]
    assert c == pytest.approx(0.1 / (1.0 - np.exp(-3.0 * 0.1)), abs=0.005)


def test_defaults_match_constructor():
    t = TeacherV8()
    assert t.acc == V8_DEFAULTS["acc"] and t.timed == V8_DEFAULTS["timed"]
    assert t.a_hard == V8_DEFAULTS["a_hard"] and t.h_max == V8_DEFAULTS["h_max"]
    assert t.roll_max == pytest.approx(np.radians(6.0)) and t.pad_source == "true"
    o = TeacherV8.v7_compat()
    assert o.acc is None and o.timed is None and o.level_amax is None and o.h_max == V7_COMPAT["h_max"]


def test_v7_compat_equals_v7_view_teacher():
    """All switches off = the V7 view teacher with the rbz low-height lens, action for action."""
    from v7.experts.teacher_view_v7 import TeacherV7View
    env = headless_env()
    old = TeacherV7View(pitch_deg=60.0, lens_deg=120.0, schedule=None, h_max=4.0)
    new = TeacherV8.v7_compat()
    steps = bad = 0
    try:
        for mode in ("random", "corners", "shin_circle", "shin_wave"):
            for seed in (37000, 37001):
                env.reset(seed=seed, options=dict(mode=mode))
                old.reset()
                new.reset()
                while True:
                    a1, i1 = old.act(env)
                    a2, i2 = new.act(env)
                    steps += 1
                    bad += not (np.array_equal(a1["move"], a2["move"]) and a1["drop"] == a2["drop"]
                                and i1["phase"] == i2["phase"])
                    _, _, term, trunc, _ = env.step(a1)
                    if term or trunc:
                        break
    finally:
        env.close()
    assert steps > 500 and bad == 0, (steps, bad)


def test_v8_lands_on_shin_circle():
    """Sandbox: the old teacher 0/50, the V8 teacher 50/50 on Shin's circle (headless)."""
    env = headless_env()
    t = TeacherV8()
    ok = 0
    try:
        for seed in range(37000, 37005):
            env.reset(seed=seed, options=dict(mode="shin_circle"))
            t.reset()
            while True:
                a, _ = t.act(env)
                _, _, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            ok += info["outcome"] == "success"
    finally:
        env.close()
    assert ok >= 4, ok


class _FakeEnv:
    def __init__(self, out):
        self.kf = object()
        self.kf_out = out


def test_pad_obs_sources():
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # yaw 90 deg
    s = dict(pad_v=np.array([5.0, 0.0, 0.0]), pad_a=np.array([1.0, 0.0, 0.0]),
             v=np.array([4.0, 0.0, 0.0]), R=R)
    out = dict(rel_pos_body=np.zeros(3), rel_vel_body=np.array([0.0, -0.8, 0.0]),
               pad_acc_body=np.array([0.0, -2.0, 0.3]), age_s=0.0)
    v, a = TeacherV8(pad_source="true").pad_obs(_FakeEnv(out), s)
    assert np.allclose(v, [5.0, 0.0, 0.0]) and np.allclose(a, [1.0, 0.0, 0.0])
    v, a = TeacherV8(pad_source="kf_acc").pad_obs(_FakeEnv(out), s)
    assert np.allclose(v, [5.0, 0.0, 0.0]) and np.allclose(a, [2.0, 0.0, 0.0])   # body -y = world +x
    v, a = TeacherV8(pad_source="kf").pad_obs(_FakeEnv(out), s)
    assert np.allclose(v, [4.8, 0.0, 0.0]) and np.allclose(a, [2.0, 0.0, 0.0])
    none = dict(rel_pos_body=None, rel_vel_body=None, pad_acc_body=None, age_s=np.inf)
    v, a = TeacherV8(pad_source="kf").pad_obs(_FakeEnv(none), s)
    assert np.allclose(v, [4.0, 0.0, 0.0]) and np.allclose(a, 0.0)                # nothing known yet


def test_make_teacher_names():
    from v8.config_v8 import make_teacher
    t = make_teacher("v8", setup="rbz")
    assert isinstance(t, TeacherV8) and t.pad_source == "true" and t.acc is not None
    assert make_teacher("v8", setup="v8").pad_source == "true"
    assert make_teacher("v8old", setup="rbz").acc is None
    assert make_teacher("v8kfa", setup="v8").pad_source == "kf_acc"
    assert make_teacher("v8kf", setup="rbzk").pad_source == "kf"
    with pytest.raises(AssertionError):
        make_teacher("v8kf", setup="rbz")               # no filter in rbz
    with pytest.raises(AssertionError):
        make_teacher("v8", setup="rb5")                 # not a setup V8 knows
    with pytest.raises(AssertionError):
        make_teacher("view", setup="v8")                # V7 teacher names are not V8 names


def test_setup_v8_faster_filter():
    """Setup v8 = rbzk + PadKF jerk setting 50 (his "2 yes", 7 Dec); rbzk keeps 2; no parent."""
    import v7.config as C7
    from v8.config_v8 import DEMO_TEACHER, SETUPS_V8, make_env, setup_env_kw
    v8 = SETUPS_V8["v8"]
    assert v8["kf_q_jerk"] == 50.0 and v8["parent"] is None and DEMO_TEACHER == "v8kfa"
    assert {k: x for k, x in v8.items() if k not in ("kf_q_jerk", "parent")} == \
        {k: x for k, x in C7.SETUPS["rbzk"].items() if k != "parent"}
    kw = setup_env_kw("v8")
    assert kw["kf"] is True and kw["kf_q_jerk"] == 50.0
    assert {k: x for k, x in kw.items() if k != "kf_q_jerk"} == C7.setup_env_kw("rbzk")
    for setup, q, cls in (("v8", 50.0, "LandingEnvV8"), ("rbzk", 2.0, "LandingEnvV7")):
        env = make_env(setup=setup, renderer="egl", seed=7)
        try:
            assert type(env).__name__ == cls and env.kf is not None and env.kf.q_jerk == q
        finally:
            env.close()


def test_kf_q_jerk_needs_kf():
    from v8.envs.landing_env_v8 import LandingEnvV8
    with pytest.raises(AssertionError):
        LandingEnvV8(renderer="egl", headless=True, kf=False, kf_q_jerk=50.0)


def test_v7_settings_unchanged():
    """V8 lives in v8/: V7's settings must not know V8 (7 Dec, his "ok")."""
    import v7.config as C7
    assert "v8" not in C7.SETUPS
    assert C7.TEACHERS == ("v7", "view")
    import inspect
    from v7.envs.landing_env_v7 import LandingEnvV7
    assert "kf_q_jerk" not in inspect.signature(LandingEnvV7.__init__).parameters


def test_eval_v8_factories_and_names():
    """eval_v8 points V7's factories to V8's in its own worker; file names go to v8/results."""
    import argparse
    import v7.config as C7
    from v8 import config_v8 as C8
    from v8.scripts import eval_v8
    old = (C7.make_env, C7.make_teacher)
    try:
        eval_v8.use_v8_factories()
        eval_v8.use_v8_factories()                      # twice is harmless
        assert C7.make_env is C8.make_env and C7.make_teacher is C8.make_teacher
        for setup, cls in (("rbz", "LandingEnvV7"), ("v8", "LandingEnvV8")):   # no self-call
            env = C7.make_env(setup=setup, renderer="egl", seed=7)
            try:
                assert type(env).__name__ == cls
            finally:
                env.close()
    finally:
        C7.make_env, C7.make_teacher = old
        for name in ("_v7_original_make_env", "_v7_original_make_teacher"):
            if hasattr(C7, name):
                delattr(C7, name)
    a = argparse.Namespace(teacher="v8kfa", ckpt=None, n=100, setup="v8", suite="shin", seed0=32000, out=None)
    assert eval_v8.output_base(a) == "v8/results/teacher_eval/dev_teacher_v8kfa_100_v8_shin"
    a = argparse.Namespace(teacher=None, ckpt="v8/results/runs/bc/last.pt", n=100, setup="v8", suite="ours",
                           seed0=30000, out=None)
    assert eval_v8.output_base(a) == "v8/results/runs/bc/dev_last_100_v8"


def test_pair_mcnemar(tmp_path):
    from v8.scripts.pair_v8 import compare, load, mcnemar_p
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 5) == pytest.approx(1.0)
    assert mcnemar_p(0, 10) == pytest.approx(2.0 / 1024)
    old = tmp_path / "old.jsonl"
    new = tmp_path / "new.jsonl"
    old.write_text('{"mode": "a", "seed": 1, "outcome": "success"}\n{"mode": "a", "seed": 2, "outcome": "timeout"}\n'
                   '{"mode": "b", "seed": 1, "outcome": "timeout"}\n')
    new.write_text('{"mode": "a", "seed": 1, "outcome": "tip_over"}\n{"mode": "a", "seed": 2, "outcome": "success"}\n'
                   '{"mode": "b", "seed": 1, "outcome": "success"}\n')
    r = compare(load(old), load(new))
    assert (r["n"], r["old"], r["new"], r["only_old"], r["only_new"]) == (3, 1, 2, 1, 2)
    assert compare(load(old), load(new), ["b"])["only_new"] == 1
