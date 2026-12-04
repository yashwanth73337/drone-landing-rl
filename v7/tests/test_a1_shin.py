"""v7 A1: the Shin et al. test-only scenarios (4 Dec 2026, paper plan).

Checks:
  1. our 4 pad paths are unchanged: pad tracks pinned from the code BEFORE A1 (git d02e23e)
  2. reset() still takes exactly two numbers from the caller's rng, for every mode
  3. shin_rw (their random walk): speed in [0, 8], turn rate within +-30 deg/s, starts at
     0 deg/s; per 0.1 s the speed changes by <= 0.5 m/s and the turn rate by <= 3 deg/s,
     and both are constant inside each 0.1 s
  4. Table V cases: straight 8 m/s; speed wave 4 to 8 m/s, period 3.2 s, no turning; circle
     4 m/s, radius 10 m; zigzag 6 m/s, heading within +-45 deg and swinging both ways; U-turn
     5 m/s, ends 180 deg turned
  5. world: shin_* modes use the Shin start rule and 30 s; our paths keep ours and 60 s;
     start and horizon can be forced; the start ranges hold over 60 starts
  6. world: a hovering drone times out at 300 decisions (30 s) on a shin_* mode, no contact
  7. world: the first contact is recorded (a drop 0.5 m above a still pad: "top")
  8. eval: --suite shin with the teacher writes the new fields and the three-rules table;
     a shin path in the ours suite is refused

Run (from the repo root):
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest v7/tests/test_a1_shin.py -v -s
"""
import hashlib
import json

import numpy as np
import pybullet as p
import pytest

from v6_drop.envs import lmf2_params as P
from v7.envs import platform_v7 as PV
from v7.envs.platform_v7 import PlatformV7

DT = P.PHYSICS_DT
PINS = {"random": "9129d5d9e65c", "straight": "0b41e168bea2", "wave": "73862479fd80",
        "corners": "d8595560c1a1"}           # computed with the pre-A1 platform_v7.py


@pytest.fixture(scope="module")
def plat():
    cid = p.connect(p.DIRECT)
    pl = PlatformV7(cid)
    yield pl
    p.disconnect(cid)


def fly(pl, seconds):
    out = []
    for _ in range(int(round(seconds / DT))):
        pl.integrate(DT)
        out.append((pl.x, pl.y, pl.psi, pl.v, pl.a, pl.w))
    return np.array(out)


def test_1_old_paths_unchanged(plat):
    for mode, pin in PINS.items():
        h = hashlib.md5()
        for s in range(5):
            rng = np.random.default_rng(1000 + s)
            plat.reset(rng, mode=mode)
            h.update(np.float64(rng.uniform()).tobytes())
            for _ in range(3000):
                plat.integrate()
                h.update(np.round([plat.x, plat.y, plat.psi, plat.v], 6).tobytes())
        print(f"\n  {mode:9s} {h.hexdigest()[:12]} (pin {pin})", end="")
        assert h.hexdigest()[:12] == pin, mode


def test_2_two_draws(plat):
    for mode in PV.ALL_MODES:
        a, b = np.random.default_rng(5), np.random.default_rng(5)
        plat.reset(a, mode=mode)
        b.uniform()
        b.integers(2 ** 62)
        assert a.uniform() == b.uniform(), mode


def test_3_random_walk(plat):
    n = int(round(PV.SHIN_RW_DT / DT))
    worst = dict(v_lo=9.0, v_hi=0.0, w=0.0, dv=0.0, dw=0.0)
    for s in range(40):
        plat.reset(np.random.default_rng(s), mode="shin_rw")
        assert 0.0 <= plat.v <= 8.0
        tr = fly(plat, 30.0)
        v, a, w = tr[:, 3], tr[:, 4], tr[:, 5]
        assert w[0] == pytest.approx(0.0, abs=np.radians(3.0) + 1e-12)
        a_blk, w_blk = a.reshape(-1, n), w.reshape(-1, n)
        assert np.allclose(w_blk, w_blk[:, :1])               # constant inside 0.1 s
        assert np.allclose(a_blk, a_blk[:, :1])
        v_blk = np.concatenate([[tr[0, 3] - a[0] * DT], v])[::n]
        worst["v_lo"] = min(worst["v_lo"], v.min())
        worst["v_hi"] = max(worst["v_hi"], v.max())
        worst["w"] = max(worst["w"], np.abs(w).max())
        worst["dv"] = max(worst["dv"], np.abs(np.diff(v_blk)).max())
        worst["dw"] = max(worst["dw"], np.abs(np.diff(w_blk[:, 0])).max())
    print("\n  40 random walks x 30 s:", {k: round(float(x), 4) for k, x in worst.items()})
    assert worst["v_lo"] >= 0.0 and worst["v_hi"] <= 8.0 + 1e-6
    assert worst["w"] <= np.radians(30.0) + 1e-9
    assert worst["dv"] <= 0.5 + 1e-6
    assert worst["dw"] <= np.radians(3.0) + 1e-9
    assert worst["v_hi"] - worst["v_lo"] > 4.0                # it really wanders


def test_4_table_v_cases(plat):
    plat.reset(np.random.default_rng(1), mode="shin_straight")
    tr = fly(plat, 30.0)
    assert np.allclose(tr[:, 3], 8.0) and np.allclose(tr[:, 5], 0.0)

    plat.reset(np.random.default_rng(1), mode="shin_wave")
    tr = fly(plat, 30.0)
    v = tr[:, 3]
    assert v.min() == pytest.approx(4.0, abs=0.01) and v.max() == pytest.approx(8.0, abs=0.01)
    assert np.allclose(tr[:, 5], 0.0)
    k_peak = np.argmax(v[: int(3.2 / DT)])
    assert k_peak * DT == pytest.approx(0.8, abs=0.02)        # quarter period
    assert v[int(3.2 / DT) + k_peak] == pytest.approx(8.0, abs=0.01)

    for s in range(4):
        plat.reset(np.random.default_rng(s), mode="shin_circle")
        tr = fly(plat, 30.0)
        assert np.allclose(tr[:, 3], 4.0)
        assert np.allclose(np.abs(tr[:, 5]), 4.0 / 10.0)
        sg = np.sign(tr[0, 5])                                  # centre 10 m to the side
        r = np.hypot(tr[:, 0] - 0.0, tr[:, 1] - sg * 10.0)       # (start at 0, 0, heading 0)
        assert np.allclose(r, 10.0, atol=0.05)

    signs = set()
    for s in range(6):
        plat.reset(np.random.default_rng(s), mode="shin_zigzag")
        tr = fly(plat, 30.0)
        psi = np.degrees(tr[:, 2])
        assert np.allclose(tr[:, 3], 6.0)
        assert np.abs(psi).max() <= 45.0 + 1e-6
        assert psi.max() > 44.0 and psi.min() < -44.0           # swings both ways
        assert np.abs(np.degrees(tr[:, 5])).max() <= 30.0 + 1e-6
        signs.add(np.sign(psi[int(4.0 / DT)]))
    assert signs == {-1.0, 1.0}                                 # first turn left or right

    for s in range(4):
        plat.reset(np.random.default_rng(s), mode="shin_uturn")
        tr = fly(plat, 30.0)
        assert np.allclose(tr[:, 3], 5.0)
        assert abs(np.degrees(tr[-1, 2])) == pytest.approx(180.0, abs=0.01)
        assert np.allclose(tr[: int(1.5 / DT) - 1, 5], 0.0)


# ---- world (tiny renderer: no EGL in this process; the eval test opens its own) -------
@pytest.fixture(scope="module")
def env():
    from v7.envs.landing_env_v7 import LandingEnvV7
    e = LandingEnvV7(renderer="tiny", seed=3)
    yield e
    e.close()


HOVER = dict(move=np.zeros(4, np.float32), drop=0)


def test_5_start_rules(env):
    from v7.envs import world_v7 as W7
    w = env.world
    env.reset(seed=1, options=dict(mode="straight"))
    assert w.start_rule == "ours" and w.horizon == W7.HORIZON == 600
    env.reset(seed=1, options=dict(mode="shin_rw"))
    assert w.start_rule == "shin" and w.horizon == 300
    env.reset(seed=1, options=dict(mode="straight", start="shin", horizon=123))
    assert w.start_rule == "shin" and w.horizon == 123
    H, yaw, v, w0 = [], [], [], []
    for s in range(60):
        _, info = env.reset(seed=500 + s, options=dict(mode="shin_rw"))
        sp = info["spawn"]
        H.append(sp["H"])
        d = (sp["yaw"] - w.plat.psi + np.pi) % (2 * np.pi) - np.pi
        yaw.append(np.degrees(d))
        v.append(np.abs(sp["v"]).max())
        w0.append(np.degrees(np.abs(sp["w_body"]).max()))
        assert max(abs(sp["dx"]), abs(sp["dy"])) <= 3.0
        assert info["start_marker_ids"]
    print(f"\n  60 shin starts: height {min(H):.2f} to {max(H):.2f} m, yaw {min(yaw):.0f} to "
          f"{max(yaw):.0f} deg, speed <= {max(v):.2f}, turn rate <= {max(w0):.1f} deg/s")
    assert 2.0 <= min(H) and max(H) <= 8.0 and max(H) > 5.0     # higher than ours (<= 5 m)
    assert max(np.abs(yaw)) <= 60.0 and max(np.abs(yaw)) > 10.0
    assert max(v) <= 1.0 and max(w0) <= 10.0 + 1e-9


def test_6_timeout_30s(env):
    env.reset(seed=2, options=dict(mode="shin_circle"))   # the pad stays within ~20 m
    for k in range(400):
        _, _, term, trunc, info = env.step(HOVER)
        if term or trunc:
            break
    print("\n  hover on shin_circle:", info["outcome"], info["t"], info["start_rule"])
    assert info["outcome"] == "timeout" and info["t"] == 300 and trunc
    assert info["first_contact"]["kind"] is None


def test_7_first_contact(env):
    env.reset(seed=3, options=dict(mode="straight", pad_speed=0.0))
    pc = env.world.plat.pad_center()
    env.reset(seed=3, options=dict(mode="straight", pad_speed=0.0,
                                   spawn=dict(pos=[pc[0], pc[1], pc[2] + 0.5], yaw=0.0)))
    _, _, term, trunc, info = env.step(dict(move=np.zeros(4, np.float32), drop=1))
    print("\n  drop on a still pad:", info["outcome"], info["first_contact"])
    assert term
    assert info["first_contact"]["kind"] == "top" and info["first_contact"]["t_s"] is not None


def test_8_eval_suite(tmp_path):
    from v7.scripts import eval_student_v7 as E
    base = str(tmp_path / "t")
    recs = E.main(["--teacher", "view", "--suite", "shin", "--paths", "shin_straight",
                   "--n", "1", "--workers", "1", "--out", base])
    assert len(recs) == 1
    r = recs[0]
    for key in ("first", "first_s", "touch_imp", "shin_ok", "shin_soft"):
        assert key in r, key
    assert r["mode"] == "shin_straight" and r["seed"] == E.SHIN_SEED0
    txt = open(base + ".txt").read()
    print("\n" + txt)
    assert "three rules" in txt and "SHIN SUITE" in txt
    assert json.loads(open(base + ".jsonl").readline())["shin_ok"] == r["shin_ok"]
    with pytest.raises(AssertionError):
        E.main(["--teacher", "view", "--paths", "shin_rw", "--n", "1", "--out", base])
    with pytest.raises(AssertionError):
        E.main(["--suite", "shin", "--n", "1", "--out", base])  # neither ckpt nor teacher
