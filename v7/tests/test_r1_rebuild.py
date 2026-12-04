"""v7 R1 tests (26 Nov 2026): the rebuild setup "rb" (design claude/V7_REBUILD_DESIGN_2026-11-25.md).

  1. lens: a 120 deg camera has fx 148 px and a 94.5 deg vertical view; set_lens(90) gives
     back EXACTLY the V6 camera numbers
  2. gimbal schedule with points (k70to45); h3to6 unchanged
  3. starts: the rb env starts every seed exactly where T2's env does (old camera geometry
     for the start), but its first picture is taken with the 120 deg lens
  4. old calls unchanged: make_env() / make_env(student_rules=True) have no new keys, no rule,
     the 90 deg lens; the old view teacher has the same k_view
  5. the blind-climb rule INSIDE the env flies exactly like the F1 rule in the test loop
  6. padacc = pad acceleration in the body frame / 2 m/s^2 and turn rate / 0.5 rad/s
  7. config: the rb setup's settings, clashing keywords refused, setup files and checkpoint
     setups (mixing refused)
  8. rb view teacher: the height it asks for really keeps the pad below the top edge for the
     wide lens and the schedule; capped at 4 m
  9. the whole rb pipeline on a tiny scale: demos -> build (extras aligned) -> helper BC (11
     targets) -> DAgger -> PPO -> dev test -> failure study; old checkpoints refused in rb
 10. camera study script, 1 flight per path and camera
Seeds: sandbox 31000+ and 35000+ (tests only).
Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -s v7/tests/test_r1_rebuild.py
(sandbox: about 10 minutes)
"""
import os

import numpy as np
import pybullet as p
import pytest
import torch

from v6_drop.envs.camera import Camera
from v6_drop.learn.student import Student
from v7 import config as C
from v7.envs import world_v7 as W7
from v7.envs.blind_climb_v7 import BlindClimb
from v7.envs.gimbal_camera import GimbalCamera
from v7.envs.landing_env_v7 import PADACC_SCALE
from v7.tests.test_f1_blind_climb import low_then_stop


# ---------------------------------------------------------------- 1, 2
def test_lens_and_schedule():
    cid = p.connect(p.DIRECT)
    try:
        old = Camera(cid, renderer="tiny")
        cam = GimbalCamera(cid, renderer="tiny", lens_deg=120.0)
        assert cam.fx == pytest.approx(256 / np.tan(np.radians(60)), rel=1e-9)
        assert cam.fx == pytest.approx(147.8, abs=0.1) and cam.vfov == pytest.approx(94.5, abs=0.1)
        cam.set_lens(90.0)
        assert (cam.fx, cam.fy, cam.vfov) == (old.fx, old.fy, old.vfov)
        assert np.array_equal(cam.proj, old.proj)
        assert GimbalCamera(cid, renderer="tiny").lens_deg == 90.0
    finally:
        p.disconnect(cid)
    k = W7.GIMBAL_SCHEDULES["k70to45"]
    for h, want in ((0.0, 70), (1.0, 70), (2.0, 65), (3.0, 60), (4.5, 52.5), (6.0, 45), (9.0, 45)):
        assert W7.scheduled_pitch(k, h) == pytest.approx(want)
    h36 = W7.GIMBAL_SCHEDULES["h3to6"]
    assert [W7.scheduled_pitch(h36, h) for h in (1, 3, 4.5, 6, 8)] == pytest.approx([60, 60, 52.5, 45, 45])


# ---------------------------------------------------------------- 3, 4, 5, 6
def test_starts_paired_and_old_calls():
    starts = {}
    for name, kw in (("t2", dict(student_rules=True, gimbal_schedule="h3to6")), ("rb", dict(setup="rb"))):
        env = C.make_env(renderer="egl", seed=7, **kw)
        try:
            starts[name] = []
            for seed in (31000, 31001, 31002):
                obs, info = env.reset(seed=seed, options=dict(mode="corners"))
                sp = info["spawn"]
                starts[name].append((np.round(sp["pos"], 9).tolist(), round(float(sp["yaw"]), 9),
                                     np.round(sp["v"], 9).tolist()))
                if name == "rb":
                    assert env.world.cam.lens_deg == 120.0 and set(obs) == {"image", "state", "priv", "padacc"}
                else:
                    assert env.world.cam.lens_deg == 90.0 and set(obs) == {"image", "state", "priv"}
        finally:
            env.close()
    assert starts["t2"] == starts["rb"]
    env = C.make_env(setup="rb", camera="w70hr", renderer="egl", seed=7)     # bigger picture
    try:
        for seed, want in zip((31000, 31001, 31002), starts["t2"]):
            obs, info = env.reset(seed=seed, options=dict(mode="corners"))
            sp = info["spawn"]
            assert (np.round(sp["pos"], 9).tolist(), round(float(sp["yaw"]), 9), np.round(sp["v"], 9).tolist()) == want
            assert env.last_frame.shape == (480, 768) and obs["image"].shape == (160, 256)
            assert env.world.cam.fx == pytest.approx(384 / np.tan(np.radians(60)))
    finally:
        env.close()
    env = C.make_env(renderer="egl", seed=0)
    try:
        assert env.climb is None and not env.padacc and env.world.cam.lens_deg == 90.0
        assert env.drop_shield is None and env.world.touch == "perfect"
    finally:
        env.close()
    assert C.make_teacher("view").k_view == pytest.approx(np.tan(np.radians(32.0)), abs=1e-3)


def test_rule_in_env_equals_f1_loop():
    env = C.make_env(student_rules=True, renderer="egl", seed=7)
    try:
        h_loop, end_loop = low_then_stop(env, BlindClimb())
    finally:
        env.close()
    env = C.make_env(student_rules=True, renderer="egl", seed=7, blind_climb=dict())
    try:
        h_env, end_env = low_then_stop(env, None)
        rep = env.climb.report()
    finally:
        env.close()
    print(f"\n[R1] F1 loop rule: max {max(h_loop):.3f} m; env rule: max {max(h_env):.3f} m, {rep}")
    assert end_loop == end_env and h_loop == h_env and rep["climb_on"] >= 1


def test_padacc():
    env = C.make_env(setup="rb", renderer="egl", seed=7)
    try:
        obs, _ = env.reset(seed=31003, options=dict(mode="corners"))
        found = False
        for _ in range(250):
            obs, _, term, trunc, info = env.step({"move": np.zeros(4, np.float32), "drop": 0})
            s = env.world.true_state()
            want = np.array([*(s["R"].T @ s["pad_a"])[:2], s["pad_w"]]) / PADACC_SCALE
            assert obs["padacc"] == pytest.approx(want.astype(np.float32), abs=1e-6)
            found |= abs(s["pad_w"]) > 0.05 or abs(env.world.plat.a) > 0.5
            if term or trunc:
                break
        assert found, "no braking or turning seen in the test flight"
    finally:
        env.close()


# ---------------------------------------------------------------- 7
def test_config_and_setup_files(tmp_path):
    env = C.make_env(setup="rb", renderer="egl", seed=0)
    try:
        cam = C.CAMERAS[C.SETUPS["rb"]["camera"]]
        assert env.world.cam.lens_deg == 120.0 and env.world.gimbal_schedule_name == cam["gimbal_schedule"]
        assert (env.world.cam.w, env.world.cam.h) == tuple(cam.get("cam_size", (512, 320)))
        assert env.drop_shield == 0.8 and env.world.touch == "sensor" and env.padacc
        assert env.climb.top_m == 1.5 and env.climb.blind_n == 5 and env.climb.low_m == 1.0
    finally:
        env.close()
    with pytest.raises(ValueError):
        C.make_env(setup="rb", renderer="egl", seed=0, gimbal_schedule="none")
    d = tmp_path / "data"
    d.mkdir()
    assert C.check_setup_file(str(d), "rb") == "rb" and C.folder_setup(str(d)) == "rb"
    with pytest.raises(SystemExit):
        C.check_setup_file(str(d), None)
    old = tmp_path / "old"
    old.mkdir()
    np.savez(old / "demos_w0_0_000.npz", a=np.zeros(1))
    with pytest.raises(SystemExit):
        C.check_setup_file(str(old), "rb")
    assert C.ckpt_setup(dict(model=None)) == "none"
    assert C.ckpt_setup(dict(config=dict(setup="rb"))) == "rb"
    C.check_ckpt_setup(dict(setup="rb"), "rb")
    with pytest.raises(SystemExit):
        C.check_ckpt_setup(dict(model=None), "rb")


# ---------------------------------------------------------------- 8
def test_rb_view_teacher():
    from v7.experts.teacher_view_v7 import MARGIN_DEG, top_edge_deg
    t = C.make_teacher("view", setup="rb")
    assert t.lens_deg == 120.0 and t.h_max == 4.0 and t.schedule is not None
    sched = W7.GIMBAL_SCHEDULES[C.CAMERAS[C.SETUPS["rb"]["camera"]]["gimbal_schedule"]]
    prev = 0.0
    for d in (4.0, 6.0, 8.0, 12.0, 20.0, 40.0):
        h = t.h_needed(d)
        top = top_edge_deg(W7.scheduled_pitch(sched, h), 120.0)
        assert h >= prev - 1e-9 and h <= 4.0 + 1e-9
        if h < 4.0:
            assert h + 1e-9 >= np.tan(np.radians(top + MARGIN_DEG)) * d
        prev = h
    assert t.h_needed(1.0) == 0.0


# ---------------------------------------------------------------- 9
@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    from v7.scripts import build_data_v7 as BD
    from v7.scripts import dagger_collect_v7 as D
    from v7.scripts import record_demos_v7 as R
    from v7.scripts import train_aux_v7 as A
    root = tmp_path_factory.mktemp("rb")
    R.main(["--setup", "rb", "--teacher", "view", "--attempts", "3", "--workers", "1",
            "--out", str(root / "demos")])
    BD.main(["--src", str(root / "demos"), "--dst", str(root / "bc_data")])
    A.main(["--name", "rb_bc", "--data", str(root / "bc_data"), "--epochs", "1", "--max-clips", "2",
            "--device", "cpu", "--no-amp", "--runs", str(root / "runs")])
    bc = root / "runs" / "rb_bc" / "last.pt"
    D.main(["--setup", "rb", "--teacher", "view", "--ckpt", str(bc), "--round", "1", "--flights", "1",
            "--workers", "1", "--beta", "0.2", "--out", str(root / "dagger" / "r1")])
    BD.main(["--src", str(root / "dagger" / "r1"), "--dst", str(root / "dagger_data" / "r1")])
    return root


def test_pipeline_data(pipeline):
    from v7.scripts.train_bc_v7 import DemosV7
    root = pipeline
    assert open(root / "demos" / "setup.txt").read().strip() == "rb"
    f = sorted((root / "demos").glob("demos_*.npz"))[0]
    z = np.load(f)
    assert z["padacc"].shape[1:] == (3,) and set(np.unique(z["seen"])) <= {0, 1}
    assert open(root / "bc_data" / "setup.txt").read().strip() == "rb"
    d = DemosV7([str(root / "bc_data"), str(root / "dagger_data" / "r1")], blind_s=3)
    assert d.setup == "rb" and len(d.a["padacc"]) == len(d.a["state"]) == len(d.a["seen"])
    c = d.clip(0, 0)
    assert c["padacc"].shape == (48, 3) and c["mask"].sum() > 0
    ck = torch.load(root / "runs" / "rb_bc" / "last.pt", weights_only=False)
    assert ck["setup"] == "rb" and ck["aux_dim"] == 11 and ck["aux"]["net.2.weight"].shape[0] == 11
    rows = open(root / "dagger" / "r1" / "summary.txt").read()
    print("\n" + rows)
    assert "touch detector" in rows


def test_pipeline_guards(pipeline, tmp_path):
    from v7.scripts import dagger_collect_v7 as D
    from v7.scripts import train_aux_v7 as A
    old = tmp_path / "old.pt"
    torch.save(dict(model=Student(256).state_dict(), size=256), old)
    with pytest.raises(SystemExit):                       # an old student in rb DAgger
        D.main(["--setup", "rb", "--teacher", "view", "--ckpt", str(old), "--round", "2", "--flights", "1",
                "--workers", "1", "--out", str(tmp_path / "r2")])
    with pytest.raises(SystemExit):                       # rb data on top of an old student
        A.main(["--name", "x", "--init", str(old), "--data", str(pipeline / "bc_data"), "--epochs", "1",
                "--max-clips", "1", "--device", "cpu", "--no-amp", "--runs", str(tmp_path / "runs")])


def test_pipeline_ppo_eval_study(pipeline, tmp_path):
    from v7.scripts import eval_student_v7 as EV
    from v7.scripts import study_failures_v7 as SF
    from v7.scripts import train_ppo_v7 as P7
    bc = str(pipeline / "runs" / "rb_bc" / "last.pt")
    common = ["--workers", "1", "--steps", "16", "--critic-min", "1", "--critic-max", "1",
              "--exam-every", "1", "--exam-n", "1", "--guard", "0", "--device", "cpu",
              "--out-root", str(tmp_path / "runs"), "--mb-chunks", "1", "--chunk", "8"]
    P7.main(["--setup", "rb", "--init", bc, "--name", "p", "--rounds", "2"] + common)
    ck = torch.load(tmp_path / "runs" / "p" / "last.pt", weights_only=False)
    assert C.ckpt_setup(ck) == "rb"
    with pytest.raises(SystemExit):                       # rb student without the setup
        P7.main(["--init", bc, "--name", "q", "--rounds", "1"] + common)
    ppo = str(tmp_path / "runs" / "p" / "r0001.pt")
    recs = EV.main(["--ckpt", ppo, "--n", "1", "--paths", "straight", "--workers", "1", "--device", "cpu",
                    "--setup", "rb"])
    assert "climb_on" in recs[0]
    assert os.path.exists(tmp_path / "runs" / "p" / "dev_r0001_1_rb.jsonl")
    rows = SF.main(["--ckpt", ppo, "--n", "1", "--paths", "straight", "--workers", "1", "--device", "cpu",
                    "--setup", "rb"])
    assert rows[0]["dev_match"]
    with pytest.raises(SystemExit):                       # rb student in the old dev test
        EV.run_task(dict(ckpt=ppo, mode="straight", seeds=[30000], device="cpu"))


# ---------------------------------------------------------------- 10
def test_camera_study(tmp_path):
    from v7.scripts import camera_study_v7 as CS
    recs = CS.main(["--n", "1", "--workers", "1", "--out", str(tmp_path / "cs")])
    assert len(recs) == 16 and {r["camera"] for r in recs} == {"now", "w60", "w70", "w70hr"}
    txt = open(str(tmp_path / "cs") + ".txt").read()
    print("\n" + txt)
    assert "paired vs now: w70" in txt and "decisions/s" in txt
    assert all(r["trouble"] is not None for r in recs)
