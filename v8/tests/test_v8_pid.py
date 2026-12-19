"""V8 PID baseline tests (v8/baselines/pid_v8.py, v8/scripts/tune_pid_v8.py).

Run:  PYTHONPATH=$PWD PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q v8/tests/test_v8_pid.py
"""
import os

import numpy as np
import pytest


def test_names():
    from v8.baselines.pid_v8 import KP_DEFAULT, VD_DEFAULT, is_pid, parse
    assert parse("pid_cam") == ("cam", KP_DEFAULT, VD_DEFAULT)
    assert parse("pid_true_kp2_vd0.6") == ("true", 2.0, 0.6)
    assert parse("pid_cam_kp0.5") == ("cam", 0.5, VD_DEFAULT)
    assert is_pid("pid_cam_kp1_vd0.3") and not is_pid("v8kfa") and not is_pid("pid_x") and not is_pid(None)
    with pytest.raises(ValueError):
        parse("pid_cam_vd0.3_kp1")


def test_make_teacher_and_one_flight_each():
    """Both versions fly a full flight through the dev test's own loop (eval_v8.run_task)."""
    from v8.baselines.pid_v8 import PIDV8
    from v8.config_v8 import make_teacher
    from v8.scripts.eval_v8 import run_task
    t = make_teacher("pid_cam_kp1_vd0.3", setup="v8")
    assert isinstance(t, PIDV8) and t.source == "cam" and t.kp == 1.0 and t.vd == 0.3
    with pytest.raises(AssertionError):
        make_teacher("pid_cam", setup="rbz")                 # no camera filter in rbz
    for kind in ("pid_true_kp1_vd0.3", "pid_cam_kp1_vd0.3"):
        recs = run_task(dict(ckpt=None, teacher=kind, mode="straight", seeds=[30001], device="cpu",
                             gimbal_schedule="none", blind_climb=False, setup="v8"))
        assert len(recs) == 1 and recs[0]["outcome"] in (
            "success", "timeout", "lost", "crash_platform", "crash_ground", "tip_over", "slide_off",
            "not_still", "hard_landing", "flip")


def test_cam_version_uses_no_true_pad_state():
    """PID-cam must not read the simulator's pad state: with the true pad state hidden, it acts."""
    from v8.baselines.pid_v8 import PIDV8
    from v8.config_v8 import make_env
    env = make_env(setup="v8", renderer="tiny", seed=0)
    try:
        env.reset(seed=30002, options=dict(mode="random"))
        pid = PIDV8("cam", 1.0, 0.3)

        class NoTruth:
            def __getattr__(self, k):
                if k == "true_state":
                    raise AssertionError("PID-cam read the true state")
                return getattr(env.world, k)
        world = env.world
        env.world = NoTruth()
        try:
            own = env.own                                      # own() reads the drone's own sensors
            env.own = lambda: (world.true_state()["R"], world.true_state()["v"])
            act, info = pid.act(env)
        finally:
            env.world, env.own = world, own
        assert act["move"].shape == (4,) and np.all(np.abs(act["move"]) <= 1.0) and info["phase"]
    finally:
        env.close()


def test_choose_rule():
    from v8.scripts.tune_pid_v8 import choose
    assert choose({(0.5, 0.3): 80, (1.0, 0.3): 90, (2.0, 0.6): 85}) == (1.0, 0.3)
    assert choose({(2.0, 0.3): 90, (1.0, 0.6): 90, (1.0, 0.3): 90}) == (1.0, 0.3)      # ties: lower KP, VD
    assert choose({(2.0, 0.3): 90, (1.0, 0.6): 90}) == (1.0, 0.6)


def test_tune_tiny(tmp_path):
    from v8.scripts.tune_pid_v8 import main
    kp, vd = main(["--kps", "1", "--vds", "0.3", "--n", "1", "--workers", "1", "--out", str(tmp_path)])
    assert (kp, vd) == (1.0, 0.3)
    txt = open(tmp_path / "choice.txt").read()
    assert "CHOSEN: KP 1, VD 0.3" in txt and "pid_true_kp1_vd0.3" in txt
    assert os.path.exists(tmp_path / "dev_teacher_pid_cam_kp1_vd0.3_1_v8.jsonl")
