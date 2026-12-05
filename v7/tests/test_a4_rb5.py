"""v7 A4 (5 Dec 2026): setup rb5 = rb with the 5 m/s^2 speed-change limit.

Checks:
  1. rb is unchanged (no rate_xy key, env rate 0.3); rb5 = rb + rate_xy 0.5 and nothing else
  2. the drone really speeds up faster in rb5: full forward command from rest, speed after 1.5 s
     about 2.9 m/s (rb) vs about 4.7 m/s (rb5) (the drone's own ~0.5 s lag included)
  3. checkpoint guard: an rb checkpoint may START rb5 PPO (allow_parent) but is refused for rb5
     everywhere else; an rb5 checkpoint is refused for rb even with allow_parent
  4. a tiny real run: rb PPO (1 round) -> --resume into rb5 under a new name; the new
     checkpoints say rb5; eval refuses them with --setup rb and flies them with --setup rb5

Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -s v7/tests/test_a4_rb5.py
"""
import numpy as np
import pytest
import torch

from v6_drop.learn.student import Student
from v7 import config as C


def test_1_setups():
    rb, rb5 = C.setup_env_kw("rb"), C.setup_env_kw("rb5")
    assert "rate_xy" not in rb and rb5["rate_xy"] == 0.5
    assert {k: v for k, v in rb5.items() if k != "rate_xy"} == rb
    assert {k: v for k, v in C.SETUPS["rb5"].items() if k not in ("rate_xy", "parent")} == C.SETUPS["rb"]
    assert C.RATE_XY == 0.3


def speed_after(setup, seconds=1.5):
    env = C.make_env(setup=setup, renderer="tiny", seed=1)
    try:
        assert env.rate_xy == (0.5 if setup == "rb5" else 0.3)
        env.reset(seed=5, options=dict(mode="straight", pad_speed=0.0))
        w = env.world
        v0 = np.asarray(w.true_state()["v"])[:2].copy()
        act = dict(move=np.array([1.0, 0.0, 0.0, 0.0], np.float32), drop=0)
        for _ in range(int(seconds * 10)):
            env.step(act)
        st = w.true_state()
        R = np.asarray(st["R"])
        v_body = R.T @ np.asarray(st["v"])
        return float(v_body[0]), float(np.linalg.norm(v0))
    finally:
        env.close()


def test_2_faster():
    v3, s3 = speed_after("rb")
    v5, s5 = speed_after("rb5")
    print(f"\n  forward speed after 1.5 s: rb {v3:.2f} m/s, rb5 {v5:.2f} m/s (start speeds {s3:.2f}, {s5:.2f})")
    assert v5 > v3 + 1.2
    assert 2.2 < v3 < 3.6 and 4.0 < v5 < 5.5


def test_3_guard():
    rb_ck, rb5_ck = dict(setup="rb"), dict(setup="rb5")
    C.check_ckpt_setup(rb_ck, "rb5", allow_parent=True)          # PPO start: allowed
    with pytest.raises(SystemExit):
        C.check_ckpt_setup(rb_ck, "rb5")                         # eval / study: refused
    with pytest.raises(SystemExit):
        C.check_ckpt_setup(rb5_ck, "rb", allow_parent=True)
    with pytest.raises(SystemExit):
        C.check_ckpt_setup(dict(), "rb5", allow_parent=True)     # old checkpoint ("none")
    C.check_ckpt_setup(rb5_ck, "rb5")


def test_4_tiny_resume(tmp_path):
    from v7.scripts import eval_student_v7 as EV
    from v7.scripts import train_ppo_v7 as P7
    ck = tmp_path / "student_rb.pt"
    torch.manual_seed(0)
    torch.save(dict(model=Student(256).state_dict(), size=256, setup="rb"), ck)
    common = ["--workers", "1", "--steps", "16", "--critic-min", "1", "--critic-max", "1",
              "--exam-every", "1", "--exam-n", "1", "--guard", "0", "--device", "cpu",
              "--out-root", str(tmp_path / "runs"), "--mb-chunks", "1", "--chunk", "8",
              "--renderer", "tiny", "--critic-rewarm", "0"]
    P7.main(["--init", str(ck), "--name", "p_rb", "--rounds", "2", "--setup", "rb"] + common)
    P7.main(["--resume", str(tmp_path / "runs" / "p_rb" / "r0001.pt"), "--name", "p_rb5",
             "--rounds", "3", "--setup", "rb5", "--train-mix", "random:0.5,shin_rw:0.5",
             "--time-penalty", "0.03"] + common)
    new = tmp_path / "runs" / "p_rb5" / "r0002.pt"
    k = torch.load(new, weights_only=False)
    assert C.ckpt_setup(k) == "rb5" and k["round"] == 2
    with pytest.raises(SystemExit):
        EV.main(["--ckpt", str(new), "--n", "1", "--paths", "straight", "--workers", "1",
                 "--device", "cpu", "--setup", "rb", "--out", str(tmp_path / "e1")])
    recs = EV.main(["--ckpt", str(new), "--n", "1", "--paths", "straight", "--workers", "1",
                    "--device", "cpu", "--setup", "rb5", "--out", str(tmp_path / "e2")])
    assert len(recs) == 1
