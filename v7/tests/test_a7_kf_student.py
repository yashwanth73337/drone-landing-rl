"""v7 A7 (6 Dec 2026): the filter numbers as student inputs (setup rbzk).

Checks:
  1. StudentV7 without filter inputs = the V6 Student, number for number (old checkpoints fly as
     before)
  2. widening: a student widened from an old one flies EXACTLY like it, whatever the filter
     numbers are (new layer at zero); once the new layer is not zero, the numbers matter
  3. load_student reads kf_dim from the weights
  4. env: rbzk gives state 11 + 10; the first 11 numbers, the picture and the flight are the same
     as rbz (same seed, same actions); the 10 filter numbers equal a separate PadKF fed with the
     same readings
  5. a tiny real run: rbz checkpoint -> --resume into rbzk (widened, old Adam state kept, new Adam
     group); --resume of the rbzk checkpoint; eval flies it with --setup rbzk and refuses rbz

Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -s v7/tests/test_a7_kf_student.py
"""
import numpy as np
import pytest
import torch

from v6_drop.learn.student import Student
from v7 import config as C
from v7.envs import pad_kf_v7 as KF
from v7.learn.student_v7 import KF_GAIN, StudentV7, kf_dim_of, load_student, student_from_state


def batch(T=6, B=2, sdim=11, seed=0):
    g = torch.Generator().manual_seed(seed)
    img = torch.randint(0, 255, (T, B, 160, 256), generator=g, dtype=torch.uint8)
    st = torch.randn(T, B, sdim, generator=g)
    return img, st


def test_1_same_as_v6():
    torch.manual_seed(0)
    old = Student(256).eval()
    new = student_from_state(old.state_dict(), 256).eval()
    assert new.kf_dim == 0
    img, st = batch()
    with torch.no_grad():
        a, b = old(img, st), new(img, st)
    for x, y in zip(a[:3], b[:3]):
        assert torch.equal(x, y)


def test_2_widen():
    torch.manual_seed(1)
    old = Student(256).eval()
    wide = student_from_state(old.state_dict(), 256, KF.KF_DIM).eval()
    img, st = batch()
    _, st21 = batch(sdim=21, seed=5)
    st21[..., :11] = st
    with torch.no_grad():
        a, b = old(img, st), wide(img, st21)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
        wide.kf_net[-1].weight.add_(0.01)
        c = wide(img, st21)
    assert not torch.allclose(a[0], c[0])
    assert KF_GAIN == 10.0 and len(wide.kf_parameters()) == 4
    assert len(wide.base_parameters()) == len(list(old.parameters()))


def test_3_load(tmp_path):
    torch.manual_seed(2)
    s0, s10 = StudentV7(256, 0), StudentV7(256, 10)
    assert kf_dim_of(s0.state_dict()) == 0 and kf_dim_of(s10.state_dict()) == 10
    torch.save(dict(model=s10.state_dict(), size=256, setup="rbzk"), tmp_path / "k.pt")
    m, ck = load_student(str(tmp_path / "k.pt"))
    assert m.kf_dim == 10 and ck["setup"] == "rbzk"


def test_4_env():
    e1 = C.make_env(setup="rbz", renderer="tiny", seed=1)
    e2 = C.make_env(setup="rbzk", renderer="tiny", seed=1)
    try:
        assert e2.observation_space["state"].shape == (21,) and e1.observation_space["state"].shape == (11,)
        o1, _ = e1.reset(seed=33, options=dict(mode="straight"))
        o2, _ = e2.reset(seed=33, options=dict(mode="straight"))
        kf = KF.PadKF()
        f = KF.features(kf.step(*e2.own(), e2.last_meas))
        assert np.allclose(o2["state"][11:], f)
        rng = np.random.default_rng(0)
        n_valid = 0
        for k in range(60):
            assert np.array_equal(o1["state"], o2["state"][:11]) and np.array_equal(o1["image"], o2["image"])
            act = dict(move=np.clip(rng.normal(0, 0.3, 4), -1, 1).astype(np.float32), drop=0)
            o1, r1, t1, u1, i1 = e1.step(act)
            o2, r2, t2, u2, i2 = e2.step(act)
            f = KF.features(kf.step(*e2.own(), e2.last_meas))
            assert np.allclose(o2["state"][11:], f, atol=1e-6)
            n_valid += int(o2["state"][20] == 1.0)
            assert r1 == r2 and t1 == t2 and i1["outcome"] == i2["outcome"]
            if t1 or u1:
                break
        print(f"\n  rbzk == rbz for {k + 1} steps; filter valid on {n_valid}")
        assert n_valid > 0
    finally:
        e1.close()
        e2.close()


def test_5_tiny(tmp_path):
    from v7.scripts import eval_student_v7 as EV
    from v7.scripts import train_ppo_v7 as P7
    ck = tmp_path / "s_rbz.pt"
    torch.manual_seed(0)
    torch.save(dict(model=Student(256).state_dict(), size=256, setup="rbz"), ck)
    common = ["--workers", "1", "--steps", "16", "--critic-min", "1", "--critic-max", "1",
              "--exam-every", "1", "--exam-n", "1", "--guard", "0", "--device", "cpu",
              "--out-root", str(tmp_path / "runs"), "--mb-chunks", "1", "--chunk", "8",
              "--renderer", "tiny", "--critic-rewarm", "0", "--train-mix", "random:0.5,shin_rw:0.5",
              "--time-penalty", "0.03"]
    P7.main(["--init", str(ck), "--name", "z", "--rounds", "2", "--setup", "rbz"] + common)
    P7.main(["--resume", str(tmp_path / "runs" / "z" / "r0001.pt"), "--name", "k", "--rounds", "3",
             "--setup", "rbzk"] + common)
    k = torch.load(tmp_path / "runs" / "k" / "r0002.pt", weights_only=False)
    assert C.ckpt_setup(k) == "rbzk" and kf_dim_of(k["model"]) == 10
    assert len(k["opt_actor"]["param_groups"]) == 2
    P7.main(["--resume", str(tmp_path / "runs" / "k" / "r0002.pt"), "--name", "k2", "--rounds", "4",
             "--setup", "rbzk"] + common)
    new = tmp_path / "runs" / "k2" / "r0003.pt"
    recs = EV.main(["--ckpt", str(new), "--n", "1", "--paths", "straight", "--workers", "1",
                    "--device", "cpu", "--setup", "rbzk", "--out", str(tmp_path / "e")])
    assert len(recs) == 1
    with pytest.raises(SystemExit):
        EV.main(["--ckpt", str(new), "--n", "1", "--paths", "straight", "--workers", "1",
                 "--device", "cpu", "--setup", "rbz", "--out", str(tmp_path / "e2")])
