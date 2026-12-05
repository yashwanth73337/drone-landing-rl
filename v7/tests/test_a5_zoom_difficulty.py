"""v7 A5 (5 Dec 2026): zoom camera (setup rbz) + adaptive difficulty levels for training flights.

Checks:
  1. old setups unchanged: rb / rb5 have no zoom; a default World has no zoom
  2. zoom: rbz uses 120 deg at <= 3 m, 90 deg at >= 5 m, linear between, tilt always 60 deg;
     below 3 m the rbz picture is IDENTICAL to rb's (same pose, same pixels)
  3. reading range: 60 poses, heights 5 to 8 m, pad 5 to 9 m ahead: rbz reads the marker more
     often than rb (the reason for the zoom)
  4. start_cfg: a level's height and yaw ranges are used; start_cfg=None gives exactly the old
     start (same seed -> same spawn)
  5. random-walk strength: scale 1.5 + turn cap 45 deg/s is harsher and stays inside its limits;
     rw=dict(scale=1) is exactly Shin's walk (same track as rw=None); rw on another path is refused
  6. curriculum maths: weights 0.15 + 4p(1-p) normalised; update with EMA 0.05; state restore;
     flight options per level (shin_rw capped at 8 m/s; level 2 of shin_rw = Shin's scenario)
  7. the real worker loop with --difficulty, all weight on level 4: every training flight is
     level 4 and its pad starts at >= 7 m/s
  8. a tiny real run: rb5 checkpoint -> --resume into rbz with --difficulty; config, metrics
     "levels", the curriculum in the checkpoint; a second --resume restores it

Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -s v7/tests/test_a5_zoom_difficulty.py
"""
import csv
import json

import numpy as np
import pybullet as p
import pytest
import torch

from v6_drop.envs import world as W6
from v7 import config as C
from v7.envs import platform_v7 as PV
from v7.scripts import train_ppo_v7 as P7


def test_1_old_setups():
    for s in ("rb", "rb5"):
        assert "lens_schedule" not in C.setup_env_kw(s)
    kz = C.setup_env_kw("rbz")
    assert kz["lens_schedule"] == "z120to90" and kz["gimbal_schedule"] == "none"
    assert kz["lens_deg"] == 120.0 and kz["rate_xy"] == 0.5 and kz["cam_size"] == (640, 400)
    rest = {k: v for k, v in kz.items() if k not in ("lens_schedule", "gimbal_schedule")}
    assert rest == {k: v for k, v in C.setup_env_kw("rb5").items() if k != "gimbal_schedule"}
    assert C.SETUPS["rbz"]["parent"] == "rb5"
    with pytest.raises(AssertionError):
        C.make_teacher("view", setup="rbz")


@pytest.fixture(scope="module")
def envs():
    out = {s: C.make_env(setup=s, renderer="tiny", seed=1) for s in ("rb", "rbz")}
    for e in out.values():
        e.reset(seed=1, options=dict(mode="straight", pad_speed=0.0))
    yield out
    for e in out.values():
        e.close()


def put(env, h, ahead, side=0.0, dyaw=0.0):
    w = env.world
    pc, psi = w.plat.pad_center(), w.plat.psi
    f = np.array([np.cos(psi), np.sin(psi), 0.0])
    s = np.array([-np.sin(psi), np.cos(psi), 0.0])
    pos = pc - ahead * f + side * s + np.array([0.0, 0.0, h])
    w.quad.reset_pose(pos.tolist(), yaw=psi + dyaw)
    return w.render()


def test_2_zoom(envs):
    w = envs["rbz"].world
    for h, lens in ((1.0, 120.0), (2.9, 120.0), (4.0, 105.0), (5.2, 90.0), (7.5, 90.0)):
        put(envs["rbz"], h + 0.0, 2.0)
        gh = w.gimbal_height(w.quad.state()["pos"])
        want = float(np.interp(gh, [3.0, 5.0], [120.0, 90.0]))
        assert w.cam.lens_deg == pytest.approx(want) and w.cam.pitch_deg == 60.0
        if h in (1.0, 7.5):
            assert w.cam.lens_deg == pytest.approx(lens, abs=0.6)
    for h in (0.6, 1.5, 2.5):                       # below 3 m: rb's picture, pixel for pixel
        a, b = put(envs["rb"], h, 1.0, 0.3, 0.1), put(envs["rbz"], h, 1.0, 0.3, 0.1)
        assert envs["rb"].world.cam.lens_deg == envs["rbz"].world.cam.lens_deg == 120.0
        assert np.array_equal(a, b)


def test_3_reading_range(envs):
    rng = np.random.default_rng(0)
    poses = [(rng.uniform(5, 8), rng.uniform(5, 9), rng.uniform(-1.5, 1.5), np.radians(rng.uniform(-15, 15)))
             for _ in range(60)]
    got = {}
    for s, env in envs.items():
        k = 0
        for h, d, l, dy in poses:
            m = env.world.measure(put(env, h, d, l, dy))
            k += int(bool(m.ok and m.confident))
        got[s] = k
    print(f"\n  marker read, heights 5 to 8 m, pad 5 to 9 m ahead: rb {got['rb']}/60, rbz {got['rbz']}/60")
    assert got["rbz"] >= got["rb"] + 10


def test_4_start_cfg(envs):
    env = envs["rb"]
    _, i1 = env.reset(seed=77, options=dict(mode="random"))
    _, i2 = env.reset(seed=77, options=dict(mode="random", start_cfg=None))
    assert i1["spawn"]["H"] == i2["spawn"]["H"] and np.allclose(i1["spawn"]["pos"], i2["spawn"]["pos"])
    H, Y = [], []
    for s in range(30):
        _, info = env.reset(seed=500 + s, options=dict(mode="random", start_cfg=dict(h=(6.0, 8.0), yaw_deg=60.0)))
        H.append(info["spawn"]["H"])
        Y.append(np.degrees(abs((info["spawn"]["yaw"] - env.world.plat.psi + np.pi) % (2 * np.pi) - np.pi)))
    assert min(H) >= 6.0 and max(H) <= 8.0 and max(Y) <= 60.0 and max(Y) > 15.0
    env.reset(seed=1, options=dict(mode="straight", pad_speed=0.0))


def test_5_rw_strength():
    cid = p.connect(p.DIRECT)
    pl = PV.PlatformV7(cid)
    dt = 0.01
    tr = {}
    for name, rw in (("none", None), ("one", dict(scale=1.0)), ("hard", dict(scale=1.5, w_max_deg=45.0))):
        pl.reset(np.random.default_rng(3), mode="shin_rw", rw=rw)
        out = []
        for _ in range(3000):
            pl.integrate(dt)
            out.append((pl.x, pl.y, pl.v, pl.w))
        tr[name] = np.array(out)
    assert np.array_equal(tr["none"], tr["one"])
    v, w = tr["hard"][:, 2], tr["hard"][:, 3]
    assert np.abs(np.degrees(w)).max() <= 45.0 + 1e-9 and v.min() >= 0.0 and v.max() <= 8.0 + 1e-9
    assert np.abs(np.diff(v[::10])).max() <= 0.75 + 1e-6
    assert np.abs(np.degrees(tr["hard"][:, 3])).max() > np.abs(np.degrees(tr["none"][:, 3])).max()
    with pytest.raises(AssertionError):
        pl.reset(np.random.default_rng(3), mode="random", rw=dict(scale=1.0))
    p.disconnect(cid)


def test_6_curriculum():
    c = P7.Curriculum(("random", "shin_rw"))
    w = c.weights()
    assert np.allclose(w["random"], 0.2)                        # all p = 0.5 -> equal
    c.update([dict(mode="random", level=0, outcome="success")] * 200
             + [dict(mode="random", level=4, outcome="lost")] * 200
             + [dict(mode="shin_rw", level=2, outcome="success"), dict(mode="random", level=None, outcome="lost")])
    w = c.weights()["random"]
    assert c.p["random"][0] > 0.99 and c.p["random"][4] < 0.01
    assert w[1] == pytest.approx(w[2]) and w[1] > 3 * w[0] and w[0] == pytest.approx(w[4], abs=1e-3)
    assert c.p["shin_rw"][2] == pytest.approx(0.5 + 0.05 * 0.5)
    c2 = P7.Curriculum(("random", "shin_rw"), json.loads(json.dumps(c.state())))
    assert c2.p["random"][0] == pytest.approx(c.p["random"][0], abs=1e-4) and c2.n == c.n
    print("\n  " + c.line(0))
    rng = np.random.default_rng(0)
    o = P7.flight_options("shin_rw", 2, rng)
    assert o == dict(mode="shin_rw", start="shin", start_cfg=dict(h=(2.0, 8.0), yaw_deg=60.0), rw=dict(scale=1.0))
    for _ in range(50):
        o4 = P7.flight_options("shin_rw", 4, rng)
        assert 7.0 <= o4["pad_speed"] <= 8.0 and o4["rw"] == dict(scale=1.5, w_max_deg=45.0)
        r4 = P7.flight_options("random", 4, rng)
        assert 7.0 <= r4["pad_speed"] <= 9.0 and "rw" not in r4 and r4["start_cfg"]["h"] == (6.0, 8.0)
    assert "pad_speed" not in P7.flight_options("random", 1, rng)


def test_7_worker_level4():
    import queue
    from v6_drop.learn import ppo as PPO
    from v6_drop.scripts import train_ppo as T6
    torch.manual_seed(0)
    model = PPO.ActorCritic(sigma_n=P7.sigma_norm())
    cq, rq = queue.Queue(), queue.Queue()
    only4 = {m: [0.0, 0.0, 0.0, 0.0, 1.0] for m in ("random", "shin_rw")}
    cq.put(("collect", T6.cpu_state(model), 300, only4))
    cq.put(("stop",))
    P7.worker(0, cq, rq, "tiny", P7.SIGMA, 2, "camera", "none", "rbz", "random:0.5,shin_rw:0.5", 0.03, True)
    _, _, arrays, _, flights, _ = rq.get()
    print(f"\n  {len(flights)} level-4 flights:", [(f["mode"], f["level"], f["pad_speed"]) for f in flights])
    assert len(flights) >= 2 and all(f["level"] == 4 for f in flights)
    assert all(f["pad_speed"] >= 7.0 for f in flights)


def test_8_tiny_run(tmp_path):
    from v6_drop.learn.student import Student
    ck = tmp_path / "student_rb5.pt"
    torch.manual_seed(0)
    torch.save(dict(model=Student(256).state_dict(), size=256, setup="rb5"), ck)
    common = ["--workers", "1", "--steps", "24", "--critic-min", "1", "--critic-max", "1",
              "--exam-every", "1", "--exam-n", "1", "--guard", "0", "--device", "cpu",
              "--out-root", str(tmp_path / "runs"), "--mb-chunks", "1", "--chunk", "8",
              "--renderer", "tiny", "--critic-rewarm", "0", "--train-mix", "random:0.5,shin_rw:0.5",
              "--time-penalty", "0.03"]
    P7.main(["--init", str(ck), "--name", "z1", "--rounds", "2", "--setup", "rbz", "--difficulty"] + common)
    out = tmp_path / "runs" / "z1"
    cfg = json.load(open(out / "config.json"))
    assert cfg["difficulty"] is True and cfg["setup"] == "rbz"
    rows = list(csv.DictReader(open(out / "metrics.csv")))
    assert rows[0]["levels"].startswith("0:")
    k = torch.load(out / "r0001.pt", weights_only=False)
    assert C.ckpt_setup(k) == "rbz" and "curriculum" in k["config"]
    P7.main(["--resume", str(out / "r0001.pt"), "--name", "z2", "--rounds", "3", "--setup", "rbz",
             "--difficulty"] + common)
    k2 = torch.load(tmp_path / "runs" / "z2" / "r0002.pt", weights_only=False)
    assert "curriculum" in k2["config"]
