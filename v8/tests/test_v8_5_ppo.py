"""V8-5 / V8-5b / V8-5c tests: the PPO reward (v8/envs/landing_env_v8.py) and v8/scripts/train_ppo_v8.py.

Run:  PYTHONPATH=$PWD PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q v8/tests/test_v8_5_ppo.py
The chain test (a few minutes on CPU): record 4 demos -> build -> train a tiny student -> PPO 3
rounds (critic warm-up 1 round, exam every round) -> resume 1 more round -> fly the PPO checkpoint
once in eval_v8.
"""
import json
import os

import numpy as np
import pytest
import torch

from v8.envs.landing_env_v8 import TIMEOUT_MARK, end_mark_v8


def test_end_marks():
    from v7.envs.reward_v7 import end_mark as end_v7
    assert end_mark_v8("timeout", None) == -5.0 == TIMEOUT_MARK
    hard = lambda v: end_mark_v8("hard_landing", {"impact": v})
    assert hard(1.5) == pytest.approx(-9.0) and hard(2.0) == pytest.approx(-10.0)
    assert hard(3.0) == pytest.approx(-12.0) and hard(5.0) == pytest.approx(-16.0)    # no lowest value
    assert end_v7("hard_landing", {"impact": 5.0}) == -10.0                         # V7 had one
    for c in ("crash_ground", "crash_platform"):
        assert end_mark_v8(c, None, 1.0) == -10.0 and end_mark_v8(c, None, 2.0) == -10.0
        assert end_mark_v8(c, None, 4.0) == pytest.approx(-14.0) == hard(4.0)       # same as landing hard
    for o in ("flip", "lost", "slide_off", "tip_over", "not_still"):
        assert end_mark_v8(o, None) == end_v7(o, None)
    td = dict(land_xy=np.array([0.1, 0.0]), impact=0.3, reason="drop", touched_before_cut=False)
    assert end_mark_v8("success", td) == end_v7("success", td, True)


def _hover(env, n=10):
    a = {"move": np.zeros(4, np.float32), "drop": 0}
    for _ in range(n):
        out = env.step(a)
        if out[2] or out[3]:
            return out
    raise AssertionError("no end")


@pytest.mark.parametrize("v8", [False, True])
def test_timeout_and_clock(v8):
    from v8.config_v8 import make_env
    kw = dict(reward_v8=True, priv_time=True) if v8 else {}
    env = make_env(setup="v8", air_drop_bonus=True, renderer="tiny", seed=0, time_penalty=0.03, **kw)
    try:
        obs, _ = env.reset(seed=123, options=dict(mode="random", horizon=3))
        assert obs["priv"].shape == ((9,) if v8 else (8,))
        assert env.observation_space["priv"].shape == obs["priv"].shape
        if v8:
            assert obs["priv"][-1] == pytest.approx(1.0)
            o2 = env.step({"move": np.zeros(4, np.float32), "drop": 0})[0]
            assert o2["priv"][-1] == pytest.approx(2.0 / 3.0, abs=1e-6)
        obs, r, term, trunc, info = _hover(env)
        assert info["outcome"] == "timeout"
        if v8:
            assert term and not trunc and info["reward_terms"]["end"] == -5.0
            assert info["reward_terms"]["end_v7"] == 0.0 and obs["priv"][-1] == 0.0
        else:
            assert trunc and not term and info["reward_terms"]["end"] == 0.0
    finally:
        env.close()


def test_crash_speed():
    from v8.config_v8 import make_env
    env = make_env(setup="v8", air_drop_bonus=True, renderer="tiny", seed=0, reward_v8=True, priv_time=True)
    try:
        env.reset(seed=5, options=dict(mode="random"))
        env._v_last = np.array([3.0, 0.0, -4.0])
        assert env.crash_speed("crash_ground") == pytest.approx(5.0)
        pv = env.world.pad_point_velocity(env.world.true_state()["pos"])
        assert env.crash_speed("crash_platform") == pytest.approx(float(np.linalg.norm(env._v_last - pv)))
        env.step({"move": np.zeros(4, np.float32), "drop": 0})              # the hook records a velocity
        v, _ = __import__("pybullet").getBaseVelocity(env.world.quad.body, physicsClientId=env.world.cid)
        assert np.allclose(env._v_last, v)
    finally:
        env.close()


def test_critic_inputs():
    from v7.learn.student_v7 import StudentV7
    from v8.scripts.train_ppo_v8 import make_ac
    for more, n in ((0, 9), (1, 14)):
        m = make_ac(StudentV7(32, 10), critic_more=more)
        assert m.critic.net[0].in_features == n + 32
        assert m.value(torch.zeros(1, 1, n), torch.zeros(1, 1, 32)).shape == (1, 1)


def test_margin_values():
    from v8.envs.landing_env_v8 import margin
    assert margin(0.0, 0.0) == pytest.approx(4.0)
    assert margin(8.0, 0.5) == pytest.approx(2.0)
    assert margin(11.0, 0.46) == pytest.approx(2 * (5 / 16) + 2 * 0.54)
    assert margin(16.0, 1.0) == 0.0 and margin(30.0, 3.0) == 0.0


def test_priv_more_and_landing_margin():
    """Critic numbers 8 + 1 + 5; the teacher lands on the random path and the margin bonus is
    added to the end mark of a safe landing (and recorded in info)."""
    from v8.config_v8 import make_env, make_teacher
    env = make_env(setup="v8", air_drop_bonus=True, renderer="tiny", seed=0, time_penalty=0.03,
                   reward_v8=True, priv_time=True, priv_more=True, margin_bonus=True)
    teacher = make_teacher("v8", setup="v8")
    try:
        seen_safe = 0
        for seed in (30000, 30001, 30002, 30003):
            obs, _ = env.reset(seed=seed, options=dict(mode="random"))
            assert obs["priv"].shape == (14,) == env.observation_space["priv"].shape
            assert np.all(np.isfinite(obs["priv"])) and obs["priv"][8] == pytest.approx(1.0)
            teacher.reset()
            while True:
                act, _ = teacher.act(env)
                obs, r, term, trunc, info = env.step(act)
                if term or trunc:
                    break
            if info["outcome"] == "success":
                seen_safe += 1
                ls, terms = info["landing_state"], info["reward_terms"]
                assert 0.0 <= ls["margin"] <= 4.0 and ls["tilt"] >= 0.0 and ls["v_rel_xy"] >= 0.0
                assert terms["end"] == pytest.approx(terms["end_v7"] + ls["margin"], abs=2e-3)
            else:
                assert "landing_state" not in info
        assert seen_safe >= 1
    finally:
        env.close()


def test_drop_floor_maths():
    from v6_drop.learn.ppo import log_prob
    from v8.scripts.train_ppo_v8 import drop_floor_at, log_prob_floor, lr_scale_at
    mean, ls = torch.zeros(3, 4), torch.full((4,), -1.0)
    logit = torch.tensor([-8.0, 0.0, 3.0])
    raw = torch.randn(3, 4) * 0.1
    for d in (torch.zeros(3), torch.ones(3)):
        assert torch.allclose(log_prob_floor(mean, ls, logit, raw, d, 0.0), log_prob(mean, ls, logit, raw, d), atol=1e-6)
    lp_move = log_prob(mean, ls, torch.full((3,), -1e4), raw, torch.zeros(3))      # move part only
    for f in (0.05, 0.3):
        y = (log_prob_floor(mean, ls, logit, raw, torch.ones(3), f) - lp_move).exp()
        n = (log_prob_floor(mean, ls, logit, raw, torch.zeros(3), f) - lp_move).exp()
        assert torch.allclose(y + n, torch.ones(3), atol=1e-5)
        assert torch.allclose(y, f + (1 - f) * torch.sigmoid(logit), atol=1e-5)
    assert drop_floor_at(0, 0.05, 400) == 0.05 and drop_floor_at(200, 0.05, 400) == pytest.approx(0.025)
    assert drop_floor_at(400, 0.05, 400) == 0.0 == drop_floor_at(599, 0.05, 400) == drop_floor_at(5, 0.0, 400)
    assert lr_scale_at(5, 0, 10, 400, 600) == pytest.approx(0.1)
    assert lr_scale_at(300, 290, 10, 400, 600) == 1.0
    assert lr_scale_at(500, 490, 10, 400, 600) == pytest.approx(0.5)
    assert lr_scale_at(599, 589, 10, 400, 600) == pytest.approx(0.005)
    assert lr_scale_at(599, 589, 10, -1, 600) == 1.0


def test_training_seeds_per_run():
    from v8.scripts.train_ppo_v8 import train_seed
    assert train_seed(0, 0) == 5_000_000 and train_seed(3, 7) == 5_300_007          # seed 0 unchanged
    assert train_seed(0, 0, 1) == 15_000_000 and train_seed(11, 99_999, 1) == 16_199_999
    assert train_seed(0, 0, 2) == 25_000_000
    s0 = {train_seed(w, k, 0) for w in range(12) for k in range(0, 100_000, 997)}
    s1 = {train_seed(w, k, 1) for w in range(12) for k in range(0, 100_000, 997)}
    assert not s0 & s1 and min(s0) > 1_050_299                                    # no overlap


def test_reference_kl_and_beta():
    from v8.scripts.train_ppo_v8 import REF_BETA_MAX, REF_BETA_MIN, adapt_beta, kl_to_ref
    ls = torch.log(torch.tensor([0.2, 0.2, 0.05, 0.3]))
    m = torch.zeros(5, 4)
    logit = torch.tensor([-3.0, 0.0, 2.0, -9.0, 9.0])
    assert torch.allclose(kl_to_ref(m, ls, logit, m.clone(), logit.clone()), torch.zeros(5), atol=1e-6)
    shifted = m.clone()
    shifted[:, 0] = 0.2                                     # one noise width in one move
    assert torch.allclose(kl_to_ref(m, ls, logit, shifted, logit), torch.full((5,), 0.5), atol=1e-6)
    k = kl_to_ref(m, ls, logit, m, logit + 1.0)
    assert torch.all(k > 0)
    ls_p = ls.clone().requires_grad_(True)                   # the mean is pushed, the noise width is not
    m_p = m.clone().requires_grad_(True)
    kl_to_ref(m_p, ls_p, logit, shifted, logit).sum().backward()
    assert m_p.grad is not None and torch.any(m_p.grad != 0)
    assert ls_p.grad is None or torch.all(ls_p.grad == 0)
    assert adapt_beta(1.0, 1.0, 0.5) == 2.0 and adapt_beta(1.0, 0.2, 0.5) == 0.5
    assert adapt_beta(1.0, 0.5, 0.5) == 1.0 and adapt_beta(1.0, 0.7, 0.5) == 1.0
    assert adapt_beta(REF_BETA_MAX, 9.0, 0.5) == REF_BETA_MAX and adapt_beta(REF_BETA_MIN, 0.0, 0.5) == REF_BETA_MIN


@pytest.fixture(scope="module")
def ppo_chain(tmp_path_factory):
    from v7.scripts.build_data_v7 import main as build
    from v8.scripts.record_demos_v8 import main as record
    from v8.scripts.train_bc_v8 import main as train
    from v8.scripts.train_ppo_v8 import main as ppo
    root = tmp_path_factory.mktemp("v8ppo")
    record(["--attempts", "4", "--workers", "2", "--out", str(root / "demos")])
    build(["--src", str(root / "demos"), "--dst", str(root / "bc_data")])
    train(["--name", "bc", "--data", str(root / "bc_data"), "--epochs", "1", "--max-clips", "4",
           "--device", "cpu", "--runs", str(root / "runs")])
    small = ["--workers", "2", "--steps", "32", "--mb-chunks", "2", "--critic-min", "1", "--critic-max", "1",
             "--exam-every", "1", "--exam-n", "1", "--exam-shin", "1", "--guard", "0", "--device", "cpu",
             "--out-root", str(root / "runs"), "--drop-floor", "0.5", "--drop-floor-end", "3",
             "--lr-decay-start", "2"]
    ppo(["--init", str(root / "runs" / "bc" / "last.pt"), "--name", "ppo", "--rounds", "3"] + small)
    return root, small


def test_ppo_runs_and_saves(ppo_chain):
    root, _ = ppo_chain
    out = root / "runs" / "ppo"
    cfg = json.load(open(out / "config.json"))
    assert cfg["setup"] == "v8" and cfg["version"] == "v8c" and cfg["time_penalty"] == 0.03
    assert cfg["ref"] == os.path.abspath(root / "runs" / "bc" / "last.pt") and cfg["ref_kl_target"] == 0.5
    assert cfg["critic_more"] == 1 and cfg["margin"] is True and cfg["priv_dim"] == 14
    assert cfg["reward_source"] == "true" and cfg["train_mix"] == "random:0.5,shin_rw:0.5"
    assert cfg["reward_v8"]["timeout"] == -5.0
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert ck["round"] == 2 and ck["ppo_start"] == 1
    assert ck["critic"]["net.0.weight"].shape[1] == 14 + ck["size"]
    assert sorted(f for f in os.listdir(out) if f.startswith("r0")) == ["r0001.pt", "r0002.pt"]
    import csv as _csv
    rows = list(_csv.DictReader(open(out / "metrics.csv")))
    assert len(rows) == 3 and rows[0]["phase"] == "critic"
    assert [float(r["floor"]) for r in rows] == pytest.approx([0.5, 0.5 * 2 / 3, 0.5 / 3], abs=1e-4)
    assert int(rows[0]["drop_req"]) > 0                      # the floor makes the drone try drops
    assert float(rows[2]["lr_actor"]) == pytest.approx(1e-5 * 0.2 * 1 / 1)   # warm-up 2/10 x fall (3-2)/(3-2)
    assert rows[0]["kl_ref"] == ""                            # critic warm-up: no actor loss
    assert float(rows[1]["kl_ref"]) < 0.05                    # start: the student IS the reference
    assert float(rows[1]["beta"]) == 1.0 and float(rows[2]["beta"]) == 0.5   # small KL -> beta halves
    assert ck["config"]["ref_beta_now"] == 0.25


def test_ppo_resume_and_eval(ppo_chain):
    from v8.scripts.eval_v8 import run_task
    from v8.scripts.train_ppo_v8 import main as ppo
    root, small = ppo_chain
    out = root / "runs" / "ppo"
    ppo(["--resume", str(out / "last.pt"), "--name", "ppo", "--rounds", "4"] + small)
    ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert ck["round"] == 3
    assert ck["config"]["ref_beta_now"] == 0.125              # resumed with the saved beta (0.25), halved again
    with pytest.raises(SystemExit):                          # other V8-5b settings than the run
        ppo(["--resume", str(out / "last.pt"), "--name", "ppo", "--rounds", "5"] + small + ["--drop-floor", "0"])
    with pytest.raises(SystemExit):                          # other V8-5c setting than the run
        ppo(["--resume", str(out / "last.pt"), "--name", "ppo", "--rounds", "5"] + small + ["--ref-kl-target", "0"])
    recs = run_task(dict(ckpt=str(out / "r0003.pt"), teacher=None, mode="random", seeds=[30000], device="cpu",
                         gimbal_schedule="none", blind_climb=False, setup="v8"))
    assert len(recs) == 1 and recs[0]["outcome"] in (
        "success", "timeout", "lost", "crash_platform", "crash_ground", "tip_over", "slide_off", "not_still",
        "hard_landing", "flip")


def test_refuses_other_setup(tmp_path):
    from v8.scripts.train_ppo_v8 import main as ppo
    p = tmp_path / "x.pt"
    torch.save(dict(model={}, size=32, config=dict(setup="rbzk")), p)
    with pytest.raises(SystemExit):
        ppo(["--init", str(p), "--name", "x", "--out-root", str(tmp_path), "--device", "cpu"])
