"""v7 A3: training mix + time cost (4 Dec 2026, his "yes").

Checks:
  1. reward: default time cost is exactly the old one (0.01 per step, same totals); 0.03 makes
     every step 0.02 lower and nothing else changes (end marks, progress, blind mark)
  2. the reason for A3, in numbers: with gamma 0.99, hovering forever is worth ~-1 at 0.01 and
     ~-3 at 0.03; the chance of a safe landing at which trying beats waiting drops from ~1/3
     to ~1/4
  3. --train-mix parsing: weights normalised; only our 4 paths and shin_rw may be trained on
     (Table V cases are refused); the default "random:1" = one mode, no extra random draws
  4. the mode draws of a worker: fixed by (run seed, worker), about the asked shares
  5. a tiny real run (CPU, tiny renderer, setup rb, 1 worker): mix random:0.5,shin_rw:0.5,
     time cost 0.03, exam with 1 flight per path + 1 shin_rw flight; config.json keeps the
     options, metrics.csv has the shin columns, the exam csv has the shin_rw row (seed 34000)
  6. the real worker loop: training flights take their modes from the mix in the documented
     order; shin_rw flights end within 300 decisions and start the pad at <= 8 m/s

Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -s v7/tests/test_a3_mix.py
"""
import csv
import json

import numpy as np
import pytest
import torch

from v6_drop.envs import reward as R6
from v6_drop.learn.student import Student
from v7.envs import reward_v7 as R7
from v7.scripts import train_ppo_v7 as P7


class Meas:
    ok, confident = True, True

    def __init__(self, p):
        self.p_body = np.array(p, float)


def true_state(p):
    return dict(rel_pos_body=np.array(p, float), R=np.eye(3))


def test_1_reward_time_cost():
    old, new, base = R7.RewardV7(), R7.RewardV7(time_penalty=0.03), R7.RewardV7(time_penalty=None)
    assert old.time_penalty == base.time_penalty == R6.TIME_PENALTY == 0.01
    path = [[3.0, 0.0, -2.0], [2.5, 0.0, -1.8], [2.0, 0.1, -1.5], [1.0, 0.0, -1.0]]
    for r in (old, new):
        r.reset(Meas(path[0]), true_state(path[0]))
    for p in path[1:]:
        a, ta = old.step(Meas(p), true_state(p))
        b, tb = new.step(Meas(p), true_state(p))
        assert ta["time"] == -0.01 and tb["time"] == -0.03
        assert b == pytest.approx(a - 0.02, abs=1e-12)
        assert ta["progress"] == tb["progress"]
    a, ta = old.step(None, true_state(path[-1]), outcome="tip_over", touchdown={})
    b, tb = new.step(None, true_state(path[-1]), outcome="tip_over", touchdown={})
    assert ta["end"] == tb["end"] == -8.0 and b == pytest.approx(a - 0.02)
    a, ta = old.step(None, true_state(path[-1]))                 # blind: no measurement
    assert ta["visibility"] == -0.05


def test_2_why():
    g = 0.99
    succ, unsafe = 13.5, -8.0
    for c, p_want in ((0.01, 0.33), (0.03, 0.23)):
        wait = -c / (1 - g)
        p = (wait - unsafe) / (succ - unsafe)                 # try beats wait above this p
        print(f"\n  time cost {c}: hover forever {wait:.1f}, try when P(safe) > {p:.2f}", end="")
        assert p == pytest.approx(p_want, abs=0.01)


def test_3_parse_mix():
    assert P7.parse_mix("random:1") == (("random",), pytest.approx(np.array([1.0])))
    m, p = P7.parse_mix("random:1,shin_rw:3")
    assert m == ("random", "shin_rw") and np.allclose(p, [0.25, 0.75])
    m, p = P7.parse_mix("straight:1, wave:1,corners:2,random:0.5,shin_rw:0.5")
    assert m == ("straight", "wave", "corners", "random", "shin_rw") and p.sum() == pytest.approx(1)
    for bad in ("shin_straight:1", "shin_uturn:1,random:1", "random:1,random:1", "random:0",
                "nothing:1"):
        with pytest.raises((AssertionError, ValueError)):
            P7.parse_mix(bad)


def test_4_mode_draws():
    m, p = P7.parse_mix("random:0.5,shin_rw:0.5")
    draws = lambda w: [m[int(r.choice(len(m), p=p))] for r in [np.random.default_rng([0, w, 23])]
                       for _ in range(2000)]
    d0, d0b, d1 = draws(0), draws(0), draws(1)
    assert d0 == d0b and d0 != d1
    share = d0.count("shin_rw") / len(d0)
    print(f"\n  worker 0: shin_rw share {share:.3f} of 2000 flights", end="")
    assert 0.45 < share < 0.55


def test_5_tiny_run(tmp_path):
    ck = tmp_path / "student_rb.pt"
    torch.manual_seed(0)
    torch.save(dict(model=Student(256).state_dict(), size=256, setup="rb"), ck)
    common = ["--workers", "1", "--steps", "16", "--critic-min", "1", "--critic-max", "1",
              "--exam-every", "1", "--exam-n", "1", "--guard", "0", "--device", "cpu",
              "--out-root", str(tmp_path / "runs"), "--mb-chunks", "1", "--chunk", "8",
              "--renderer", "tiny", "--setup", "rb"]
    P7.main(["--init", str(ck), "--name", "a3", "--rounds", "2", "--train-mix",
             "random:0.5,shin_rw:0.5", "--time-penalty", "0.03", "--exam-shin", "1",
             "--critic-rewarm", "0"] + common)
    out = tmp_path / "runs" / "a3"
    cfg = json.load(open(out / "config.json"))
    assert cfg["train_mix"] == "random:0.5,shin_rw:0.5" and cfg["time_penalty"] == 0.03
    assert cfg["exam_shin"] == 1
    rows = list(csv.DictReader(open(out / "metrics.csv")))
    assert len(rows) == 2 and "shin_flights" in rows[0] and "shin_safe" in rows[0]
    ex = list(csv.DictReader(open(out / "exam_r0001.csv")))
    print("\n  exam rows:", [(r["mode"], r["seed"], r["outcome"], r["shin_ok"]) for r in ex])
    assert [r["mode"] for r in ex] == ["random", "straight", "wave", "corners", "shin_rw"]
    assert ex[-1]["seed"] == "34000"
    with pytest.raises(AssertionError):                      # Table V paths are test only
        P7.main(["--init", str(ck), "--name", "bad", "--rounds", "1", "--train-mix",
                 "shin_zigzag:1"] + common)


def test_6_worker_flies_the_mix():
    """The real worker loop (in this process): training flights get modes from the mix, and
    shin_rw flights use Shin's start rule and 30 s limit."""
    import queue
    from v6_drop.learn import ppo as PPO
    from v6_drop.scripts import train_ppo as T6
    torch.manual_seed(0)
    model = PPO.ActorCritic(sigma_n=P7.sigma_norm())
    cq, rq = queue.Queue(), queue.Queue()
    cq.put(("collect", T6.cpu_state(model), 400))
    cq.put(("stop",))
    run_seed = 2                                       # its first draws: shin_rw, random, shin_rw
    P7.worker(0, cq, rq, "tiny", P7.SIGMA, run_seed, "camera", "none", "rb", "random:0.5,shin_rw:0.5",
              0.03)
    _, w, arrays, last_v, flights, n_veto = rq.get()
    modes = [f["mode"] for f in flights]
    print(f"\n  {len(flights)} training flights: {modes}; outcomes {[f['outcome'] for f in flights]}")
    assert len(flights) >= 3 and set(modes) == {"random", "shin_rw"}
    m, p = P7.parse_mix("random:0.5,shin_rw:0.5")
    r = np.random.default_rng([run_seed, 0, 23])
    want = [m[int(r.choice(len(m), p=p))] for _ in range(len(flights))]
    assert modes == want                                          # the documented draw
    assert all(f["steps"] <= 300 for f in flights if f["mode"] == "shin_rw")   # 30 s limit
    assert all(f["pad_speed"] <= 8.0 for f in flights if f["mode"] == "shin_rw")
