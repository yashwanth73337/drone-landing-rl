"""V8-5 / V8-5b / V8-5c: PPO from the V8 DAgger student (8 Dec 2026, his "rewards seem good";
V8-5b after the failure study, his "yes" to fix 1 to 4; V8-5c his "v8-5c first").

V8-5c (the DEFAULTS of this file since 8 Dec night; v8_ppo_b used the V8-5b version, md5
2da9c8464a0ad78917325bca3314e56f, = --ref-kl-target 0): V8-5b + "stay close to round 10".
  The reference policy is the --init student (v8_r10), FROZEN. In every training flight each
  worker also runs it on the same picture and sensor numbers (its own memory, reset at each
  flight start) and stores its move mean and drop logit. PPO's loss gets
      + beta x KL(reference || PPO policy) per step
        = sum over the 4 moves of (mean - ref mean)^2 / (2 std^2)   (std = PPO's noise width,
          not trained by this term)
        + KL of the two drop chances (without the exploration floor).
  beta is set each round automatically (PPO paper, Schulman et al. 2017, adaptive KL): after a
  PPO round, if the mean KL > 1.5 x target: beta x 2; if < target / 1.5: beta / 2; kept within
  [0.01, 100]; start 1; not changed during the critic warm-up. Target 0.5 = on average about one
  noise width of drift in one move (e.g. 0.2 m/s sideways), the size of PPO's own exploration.
  Why: v8_ppo_b gained on shin_rw (44 -> 68, p = 0.0003) but forgot our paths (394 -> 380,
  p = 0.001); nothing in its practice reminded it of what our wave and corner paths need.

V8-5b (the DEFAULTS of this file since 8 Dec noon; the first run v8_ppo used the V8-5 version,
md5 3fa1e6c6a86a9947853821627746a08b, = --drop-floor 0 --critic-more 0 --no-margin
--lr-decay-start -1 --rounds 300):
  1 drop exploration: during training the drop is sampled with chance
        p = floor + (1 - floor) x sigmoid(logit),   floor = 0.05 x max(0, 1 - round / 400)
    and the PPO ratio uses the same p (the floor of each step is stored with it). Why: the study
    showed the drone rides on the pad without cutting the motors and its drop chance is ~0, so
    PPO never tries a drop there. The shield blocks drops that would land above 0.8 m/s (from
    higher than ~3 cm), at no cost. The exams and every test fly without the floor.
  2 the critic sees 14 numbers: V7's 8, time left, drone roll and pitch, pad acceleration
    along / sideways, pad turn rate (LandingEnvV8 priv_time + priv_more).
  3 margin bonus on safe landings (LandingEnvV8 margin_bonus): + up to 2 for low tilt and + up
    to 2 for low horizontal speed relative to the pad, at the landing moment.
  4 600 rounds; the actor learning rate falls linearly to 0 from round 400 to round 600.

V7's PPO (v7/scripts/train_ppo_v7.py, A3/A4 runs) with the V8 parts. Reused unchanged by import:
the PPO maths (v6_drop/learn/ppo.py: act, gae, chunks, clipped loss; v6 train_ppo.learn / save /
gather), the student and its memory unroll (v7 ActorCriticV7, StudentV7), the clean dev exam
(V7 fly_clean, exam_tasks, run_exam, exam_line: our 4 paths on seeds 30000+, shin_rw on 34000+),
the training mix parser and the noise widths. V8 here:
  setup     v8 (v8/config_v8.py): zoom camera, blind-climb rule, shield + touch detector, the
            faster PadKF; the --init / --resume checkpoint must be a V8 student (setup v8, filter
            inputs). Not widened (the filter net is already trained by copying).
  reward    LandingEnvV8(reward_v8=True) (v8/envs/landing_env_v8.py): timeout -5 and a REAL end;
            hard landing without a lowest value; crashes -10 - 2 x max(speed - 2, 0). Plus the
            V7 terms: time cost 0.03 per step (--time-penalty), blind -0.05, progress from the
            TRUE distance and height (--reward-source true), safe +10 + centre + soft + air-drop
            bonus, unsafe -8, flip / lost -10, gamma 0.99, shield block cost 0.
  critic    NEW (warm-up first: the actor is frozen until the critic explains >= 50 % of the
            returns, 5 to 20 rounds); its inputs: see V8-5b point 2 (V8-5: 9 = V7's 8 + time left).
  paths     training flights: --train-mix random:0.5,shin_rw:0.5 (as DAgger). Shin's Table V paths
            (straight 8 m/s, wave, circle, zigzag, U-turn) are never flown here.
  seeds     training flights 5,000,000 + 10,000,000 x --seed + 100,000 x worker + k (V8 only;
            demos 900000+, DAgger 960000 to 1050299). The 10,000,000 x --seed part was added on
            9 Dec (his "cool" to the final-test plan): seeds 1 and 2 practise on their own flights;
            --seed 0 (v8_ppo, v8_ppo_b, v8_ppo_c) is unchanged. Exams as V7: 25 flights per path of ours (seeds 30000+) + 50
            shin_rw (34000+), every 10 rounds, clean.
  guard     stop if an exam is below 85 % on our paths (the start is ~98 %).
Keep rule V8-5b (fixed 8 Dec before the run; NOTES_V8): the LAST checkpoint is kept only if
  (1) our dev 400 (seeds 30000+) >= 388 / 400, and
  (2) shin_rw 100 flights on FRESH seeds 35000+ is better than v8_r10 on the same seeds in the
      paired test (p < 0.05). (V8-5 used 34000+; those flights have been looked at.)
  Otherwise v8_r10 stays the V8 student. The Shin suite is a test only, after the choice.

Run (repo root; charger in):
  nohup python -m v8.scripts.train_ppo_v8 --init v8/results/runs/v8_r10/last.pt --name v8_ppo_b \\
        > v8/results/v8_ppo_b.log 2>&1 &
Watch:  tail -f v8/results/v8_ppo_b.log | grep --line-buffered -E "^\\[(ppo|exam|guard|done)"
Stop:   pkill -f "v8.scripts.train_ppo_v8"     (last.pt is kept; --resume continues)
Output: v8/results/runs/<name>/: last.pt every round, r<round>.pt + exam_r<round>.csv at each exam,
        metrics.csv, config.json. Checkpoints load in eval_v8 (--ckpt) as they are.
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import time

import numpy as np
import torch
from torch import nn

from v6_drop.scripts import train_ppo as T6
from v7.scripts import train_ppo_v7 as P7

RUNS = os.path.join("v8", "results", "runs")
SETUP = "v8"
ROLL_SEED0 = 5_000_000
SEED_PER_RUN = 10_000_000
SEED_PER_WORKER = P7.SEED_PER_WORKER
PRIV_DIM_V8 = 9                         # V8-5: V7's 8 + time left
PRIV_DIM_V8B = 14                       # V8-5b: + roll, pitch, pad acc along / sideways, turn rate
DEFAULTS = dict(train_mix="random:0.5,shin_rw:0.5", time_penalty=0.03, reward_source="true",
                exam_shin=50, guard=85.0, rounds=600, drop_floor=0.05, drop_floor_end=400,
                lr_decay_start=400, critic_more=1, ref_kl_target=0.5, ref_beta0=1.0)
REWARD_V8 = dict(timeout=-5.0, hard="-8 - 2 (impact - 1), no lowest value",
                 crash="-10 - 2 max(speed - 2, 0)", flip=-10.0, lost=-10.0, unsafe=-8.0,
                 critic_clock=True)
# what a run made with an older version (no such keys in its config) used:
V85_SETTINGS = dict(drop_floor=0.0, critic_more=0, margin=False, lr_decay_start=-1, ref_kl_target=0.0)
REF_BETA_MIN, REF_BETA_MAX = 0.01, 100.0


def adapt_beta(beta, kl, target):
    """PPO paper's adaptive KL weight (one step)."""
    if kl > 1.5 * target:
        beta *= 2.0
    elif kl < target / 1.5:
        beta /= 2.0
    return float(min(max(beta, REF_BETA_MIN), REF_BETA_MAX))


def kl_to_ref(move_mean, log_std, drop_logit, ref_mean, ref_logit):
    """KL(reference || policy) per step: moves as Normals with the policy's (detached) std,
    drops as Bernoullis (no floor)."""
    import torch.nn.functional as F
    std = log_std.detach().exp()
    kl_move = (0.5 * ((move_mean - ref_mean) / std) ** 2).sum(-1)
    p_ref = torch.sigmoid(ref_logit)
    kl_drop = (p_ref * (F.logsigmoid(ref_logit) - F.logsigmoid(drop_logit))
               + (1.0 - p_ref) * (F.logsigmoid(-ref_logit) - F.logsigmoid(-drop_logit)))
    return kl_move + kl_drop


def priv_dim(critic_more):
    return PRIV_DIM_V8B if critic_more else PRIV_DIM_V8


def drop_floor_at(rnd, floor0, end):
    """V8-5b fix 1: the drop floor of a round (floor0 at round 0, 0 from round `end` on)."""
    if floor0 <= 0.0 or end <= 0:
        return 0.0
    return float(floor0) * max(0.0, 1.0 - rnd / float(end))


def lr_scale_at(rnd, k, warmup, decay_start, rounds):
    """Actor learning-rate factor: V7's warm-up over `warmup` PPO rounds, then (V8-5b fix 4)
    a linear fall from 1 at round decay_start to 0 at round `rounds` (decay_start < 0: none)."""
    f = min(1.0, (k + 1) / warmup)
    if decay_start >= 0 and rnd >= decay_start:
        f *= max(0.0, (rounds - rnd) / float(rounds - decay_start))
    return f


# ---- V8-5b fix 1: the drop floor in the PPO maths (v6_drop/learn/ppo.py + the floor) ---------
def log_prob_floor(move_mean, log_std, drop_logit, move_raw, drop, floor):
    """log pi(a | o) with the drop chance p = floor + (1 - floor) sigmoid(logit).
    floor = 0 gives exactly v6 ppo.log_prob."""
    import torch.nn.functional as F
    from v6_drop.learn.ppo import LOG_2PI
    std = log_std.exp()
    lp_move = (-0.5 * ((move_raw - move_mean) / std) ** 2 - log_std - 0.5 * LOG_2PI).sum(-1)
    floor = torch.as_tensor(floor, dtype=drop_logit.dtype, device=drop_logit.device)
    log1m_f = torch.log1p(-floor)
    lp_yes = torch.logaddexp(torch.log(floor), log1m_f + F.logsigmoid(drop_logit))
    lp_no = log1m_f + F.logsigmoid(-drop_logit)
    d = drop.to(drop_logit.dtype)
    return lp_move + d * lp_yes + (1.0 - d) * lp_no


@torch.no_grad()
def act_floor(model, obs, hc, rng, floor):
    """v6 ppo.act (stochastic) with the drop floor. Returns (action, record, new hc)."""
    import math
    img = torch.as_tensor(obs["image"]).reshape(1, 1, *obs["image"].shape)
    st = torch.as_tensor(obs["state"], dtype=torch.float32).reshape(1, 1, -1)
    pv = torch.as_tensor(obs["priv"], dtype=torch.float32).reshape(1, 1, -1)
    feats, hc2 = model.unroll(img, st, hc, torch.zeros(1, 1))
    mean, logit = model.heads(feats)
    log_std = model.clamped_log_std()
    mean, logit = mean[0, 0].numpy().astype(np.float64), float(logit[0, 0])
    p = 1.0 / (1.0 + math.exp(-logit))
    p_eff = floor + (1.0 - floor) * p
    move_raw = mean + rng.normal(0.0, 1.0, 4) * np.exp(log_std.numpy())
    drop = int(rng.random() < p_eff)
    lp = log_prob_floor(torch.as_tensor(mean), log_std.double(), torch.tensor(logit, dtype=torch.float64),
                        torch.as_tensor(move_raw), torch.tensor(drop), float(floor))
    v = float(model.value(pv, feats)[0, 0])
    action = {"move": np.clip(move_raw, -1.0, 1.0).astype(np.float32), "drop": drop}
    rec = dict(move_raw=move_raw.astype(np.float32), drop=drop, logp=float(lp), value=v, p_drop=p,
               floor=float(floor))
    return action, rec, hc2


def ppo_losses_floor(model, batch, clip=0.2, train_actor=True, ent_coef=0.0, ref_beta=0.0):
    """v6 ppo.ppo_losses with log_prob_floor (batch["floor"] = the floor of each step) and,
    when the batch has the reference outputs, + ref_beta x KL(reference || policy)."""
    from v6_drop.learn.ppo import entropy
    hc = (batch["h0"], batch["c0"])
    if train_actor:
        feats, _ = model.unroll(batch["image"], batch["state"], hc, batch["starts"])
    else:
        with torch.no_grad():
            feats, _ = model.unroll(batch["image"], batch["state"], hc, batch["starts"])
    v = model.value(batch["priv"], feats)
    v_loss = 0.5 * (v - batch["target"]).pow(2).mean()
    stats = dict(v_loss=float(v_loss.detach()))
    if not train_actor:
        return v_loss, stats
    mean, logit = model.heads(feats)
    log_std = model.clamped_log_std()
    lp = log_prob_floor(mean, log_std, logit, batch["move_raw"], batch["drop"], batch["floor"])
    log_ratio = lp - batch["logp_old"]
    ratio = log_ratio.exp()
    adv = batch["adv"]
    surr = torch.min(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    pg_loss = -surr.mean()
    ent = entropy(log_std, logit).mean()
    with torch.no_grad():
        kl = float(((ratio - 1) - log_ratio).mean())
        clipfrac = float(((ratio - 1).abs() > clip).float().mean())
        ratio_dev = float((ratio - 1).abs().max())
    stats.update(pg_loss=float(pg_loss.detach()), entropy=float(ent.detach()), kl=kl, clipfrac=clipfrac,
                 ratio_dev=ratio_dev)
    loss = pg_loss + v_loss - ent_coef * ent
    if "ref_mean" in batch:
        kl_ref = kl_to_ref(mean, log_std, logit, batch["ref_mean"], batch["ref_logit"]).mean()
        stats["kl_ref"] = float(kl_ref.detach())
        if ref_beta > 0.0:
            loss = loss + ref_beta * kl_ref
    return loss, stats


def to_batch_floor(chunks, idx, device):
    from v6_drop.learn import ppo as PPO
    b = PPO.to_batch(chunks, idx, device)
    for k in ("floor", "ref_mean", "ref_logit"):
        if k in chunks:
            b[k] = torch.as_tensor(chunks[k][idx], dtype=torch.float32).transpose(0, 1).contiguous().to(device)
    return b


def learn(model, opt_a, opt_c, chunks, a, device, train_actor, lr_a, ref_beta=0.0):
    """v6 train_ppo.learn with the floor-aware batch and loss (+ the reference KL)."""
    for g in opt_a.param_groups:
        g["lr"] = lr_a
    n = len(chunks["reward"])
    rng = np.random.default_rng()
    stats, stop, epochs = [], False, 0
    for _ in range(a.epochs):
        perm = rng.permutation(n)
        for i in range(0, n, a.mb_chunks):
            b = to_batch_floor(chunks, perm[i:i + a.mb_chunks], device)
            loss, st = ppo_losses_floor(model, b, a.clip, train_actor, a.ent_coef, ref_beta)
            opt_a.zero_grad(set_to_none=True)
            opt_c.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.critic.parameters(), a.grad_clip)
            opt_c.step()
            if train_actor:
                torch.nn.utils.clip_grad_norm_(model.actor_parameters(), a.grad_clip)
                opt_a.step()
            stats.append(st)
            if train_actor and st["kl"] > a.kl_stop:
                stop = True
                break
        epochs += 1
        if stop:
            break
    m = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
    m["epochs"] = epochs
    m["kl_stop"] = stop
    return m


class CriticV8(nn.Module):
    """V6 Critic with more private numbers (V8-5: 9; V8-5b: 14)."""

    def __init__(self, feat=256, hidden=256, priv_dim=PRIV_DIM_V8):
        super().__init__()
        self.priv_dim = int(priv_dim)
        self.use_priv = True
        self.net = nn.Sequential(nn.Linear(self.priv_dim + feat, hidden), nn.ELU(),
                                 nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, 1))

    def forward(self, priv, feats):
        return self.net(torch.cat([priv, feats], dim=-1)).squeeze(-1)


def make_ac(student, sigma=P7.SIGMA, critic_more=1):
    """ActorCriticV7 (V7 student, memory unroll, noise) with the V8 critic."""
    from v7.learn.student_v7 import ActorCriticV7
    m = ActorCriticV7(student=student, sigma_n=P7.sigma_norm(sigma))
    m.critic = CriticV8(student.size, priv_dim=priv_dim(critic_more))
    return m


def make_env_ppo(renderer, seed=0, reward_source="true", time_penalty=0.03, critic_more=1, margin=True):
    from v8.config_v8 import make_env
    return make_env(setup=SETUP, air_drop_bonus=True, renderer=renderer, seed=seed,
                    reward_source=reward_source, time_penalty=time_penalty,
                    reward_v8=True, priv_time=True, priv_more=bool(critic_more), margin_bonus=bool(margin))


def train_seed(w, k, run_seed=0):
    """Seed of training flight k of worker w in a run with --seed run_seed."""
    assert 0 <= w and 0 <= k < SEED_PER_WORKER and 0 <= run_seed < 10
    return ROLL_SEED0 + SEED_PER_RUN * int(run_seed) + SEED_PER_WORKER * w + k


# ------------------------------------------------------------------ worker process
def worker(w, cmd_q, res_q, renderer, sigma, run_seed, reward_source, mix, time_penalty, kf_dim, size,
           critic_more=1, margin=True, ref_path=None):
    torch.set_num_threads(1)
    from v6_drop.learn import ppo as PPO
    from v7.learn.student_v7 import StudentV7, student_from_state
    model = make_ac(StudentV7(size, kf_dim), sigma, critic_more).eval()
    ref = None
    if ref_path is not None:                       # V8-5c: the frozen reference (v8_r10)
        rk = torch.load(ref_path, map_location="cpu", weights_only=False)
        ref = make_ac(student_from_state(rk["model"], int(rk["size"]), kf_dim), sigma, critic_more).eval()
    hc_ref = None
    env = make_env_ppo(renderer, reward_source=reward_source, time_penalty=time_penalty,
                       critic_more=critic_more, margin=margin)
    rng = np.random.default_rng([int(run_seed), w, 11])
    mix_modes, mix_p = P7.parse_mix(mix)
    rng_mix = np.random.default_rng([int(run_seed), w, 23]) if len(mix_modes) > 1 else None
    ep_count, need_reset, obs, hc = 0, True, None, None
    ep = {}
    try:
        while True:
            msg = cmd_q.get()
            if msg[0] == "stop":
                break
            if msg[0] == "exam":
                _, sd, tasks = msg
                model.load_state_dict(sd)
                rows = [P7.fly_clean(env, model.student, m, s) for m, s in tasks]
                need_reset = True                       # the training flight was interrupted
                res_q.put(("exam", w, rows))
                continue
            _, sd, T, floor = msg
            model.load_state_dict(sd)
            keys = ("image", "state", "priv", "move_raw", "drop", "logp", "value", "start",
                    "h", "c", "reward", "terminated", "truncated", "boot", "p_drop", "floor") + \
                (("ref_mean", "ref_logit") if ref is not None else ())
            buf = {k: [] for k in keys}
            flights, n_veto, n_drop_req = [], 0, 0
            for _ in range(T):
                start = 0
                if need_reset:
                    seed = train_seed(w, ep_count, run_seed)
                    ep_count += 1
                    mode = (mix_modes[0] if len(mix_modes) == 1
                            else mix_modes[int(rng_mix.choice(len(mix_modes), p=mix_p))])
                    obs, info0 = env.reset(seed=seed, options=dict(mode=mode))
                    hc = model.zero_hc()
                    hc_ref = ref.zero_hc() if ref is not None else None
                    ep = dict(seed=seed, mode=mode, level=None,
                              pad_speed=round(float(info0["pad_speed"]), 3), ret=0.0, steps=0)
                    need_reset, start = False, 1
                buf["h"].append(hc[0][0, 0].numpy().copy())
                buf["c"].append(hc[1][0, 0].numpy().copy())
                if ref is not None:
                    with torch.no_grad():
                        img = torch.as_tensor(obs["image"]).reshape(1, 1, *obs["image"].shape)
                        st = torch.as_tensor(obs["state"], dtype=torch.float32).reshape(1, 1, -1)
                        f_ref, hc_ref = ref.unroll(img, st, hc_ref, torch.zeros(1, 1))
                        m_ref, l_ref = ref.heads(f_ref)
                    buf["ref_mean"].append(m_ref[0, 0].numpy().astype(np.float32))
                    buf["ref_logit"].append(np.float32(l_ref[0, 0]))
                action, rec, hc = act_floor(model, obs, hc, rng, floor)
                for k in ("move_raw", "drop", "logp", "value", "p_drop", "floor"):
                    buf[k].append(rec[k])
                n_drop_req += rec["drop"]
                for k in ("image", "state", "priv"):
                    buf[k].append(obs[k])
                buf["start"].append(start)
                obs, r, term, trunc, info = env.step(action)
                n_veto += int(bool(info.get("shield_veto")))
                trunc = bool(trunc and not term)
                buf["reward"].append(r)
                buf["terminated"].append(bool(term))
                buf["truncated"].append(trunc)
                buf["boot"].append(PPO.value_of(model, obs, hc) if trunc else 0.0)
                ep["ret"] += r
                ep["steps"] += 1
                if term or trunc:
                    td = info.get("touchdown") or {}
                    ls = info.get("landing_state") or {}
                    flights.append(dict(ep, ret=round(ep["ret"], 3), outcome=info["outcome"],
                                        reason=td.get("reason"),
                                        impact=None if td.get("impact") is None else round(td["impact"], 3),
                                        touched_before_cut=td.get("touched_before_cut"),
                                        crash_speed=info.get("crash_speed"), margin=ls.get("margin")))
                    need_reset = True
            last_value = 0.0 if need_reset else PPO.value_of(model, obs, hc)
            arrays = {k: np.asarray(v) for k, v in buf.items()}
            arrays["image"] = arrays["image"].astype(np.uint8)
            res_q.put(("roll", w, arrays, float(last_value), flights, n_veto, n_drop_req))
    finally:
        env.close()


# ------------------------------------------------------------------ learner
def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", help="V8 student checkpoint (setup v8, filter inputs): v8_r10/last.pt")
    ap.add_argument("--resume", help="a V8 PPO last.pt to continue")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-root", default=RUNS)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--steps", type=int, default=256, help="steps per worker per round")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--mb-chunks", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--kl-stop", type=float, default=0.02)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--lr-actor", type=float, default=1e-5)
    ap.add_argument("--lr-critic", type=float, default=3e-4)
    ap.add_argument("--actor-warmup", type=int, default=10)
    ap.add_argument("--critic-min", type=int, default=5)
    ap.add_argument("--critic-max", type=int, default=20)
    ap.add_argument("--ev-target", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=DEFAULTS["rounds"], help="total rounds incl. the critic warm-up")
    ap.add_argument("--exam-every", type=int, default=10)
    ap.add_argument("--exam-n", type=int, default=25, help="dev exam flights PER PATH (our 4 paths)")
    ap.add_argument("--exam-shin", type=int, default=DEFAULTS["exam_shin"], help="shin_rw exam flights (seeds 34000+)")
    ap.add_argument("--guard", type=float, default=DEFAULTS["guard"], help="stop if an exam is below this %")
    ap.add_argument("--sigma", type=float, nargs=4, default=list(P7.SIGMA))
    ap.add_argument("--reward-source", choices=["camera", "true"], default=DEFAULTS["reward_source"])
    ap.add_argument("--critic-rewarm", type=int, default=0)
    ap.add_argument("--train-mix", default=DEFAULTS["train_mix"])
    ap.add_argument("--time-penalty", type=float, default=DEFAULTS["time_penalty"])
    ap.add_argument("--drop-floor", type=float, default=DEFAULTS["drop_floor"],
                    help="V8-5b fix 1: lowest drop chance in training at round 0 (0 = off)")
    ap.add_argument("--drop-floor-end", type=int, default=DEFAULTS["drop_floor_end"],
                    help="round from which the drop floor is 0 (linear fall before)")
    ap.add_argument("--critic-more", type=int, choices=(0, 1), default=DEFAULTS["critic_more"],
                    help="V8-5b fix 2: 14 critic inputs (1) or V8-5's 9 (0)")
    ap.add_argument("--no-margin", dest="margin", action="store_false",
                    help="V8-5b fix 3 off (V8-5: no margin bonus)")
    ap.add_argument("--lr-decay-start", type=int, default=DEFAULTS["lr_decay_start"],
                    help="V8-5b fix 4: actor lr falls linearly to 0 from this round to --rounds (-1 = off)")
    ap.add_argument("--ref-kl-target", type=float, default=DEFAULTS["ref_kl_target"],
                    help="V8-5c: target mean KL to the reference (0 = no reference)")
    ap.add_argument("--ref-beta0", type=float, default=DEFAULTS["ref_beta0"])
    ap.add_argument("--ref", default=None, help="reference checkpoint (default: --init; on --resume: the run's)")
    ap.add_argument("--renderer", choices=["egl", "tiny"], default="egl")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None):
    from v6_drop.learn import ppo as PPO
    from v7.config import check_ckpt_setup
    from v7.envs.landing_env_v7 import VXY_MAX, VZ_MAX, YAW_RATE_MAX
    from v7.envs.pad_kf_v7 import KF_DIM
    from v7.learn.student_v7 import kf_dim_of, student_from_state
    a = parse(argv)
    assert (a.init is not None) + (a.resume is not None) == 1, "give exactly one of --init / --resume"
    mix_modes, mix_p = P7.parse_mix(a.train_mix)
    out = os.path.join(a.out_root, a.name)
    if a.init and os.path.exists(os.path.join(out, "last.pt")):
        raise SystemExit(f"{out} already has last.pt: choose another --name (or --resume)")
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    act_scale = np.array([VXY_MAX, VXY_MAX, VZ_MAX, YAW_RATE_MAX])
    ck = torch.load(a.init or a.resume, map_location=device, weights_only=False)
    check_ckpt_setup(ck, SETUP, "--init" if a.init else "--resume")
    if kf_dim_of(ck["model"]) != KF_DIM:
        raise SystemExit("the student must have the filter inputs (a V8 student)")
    assert 0.0 <= a.drop_floor < 1.0, a.drop_floor
    assert a.lr_decay_start < 0 or a.lr_decay_start < a.rounds, (a.lr_decay_start, a.rounds)
    if a.resume:
        if ck.get("critic", {}).get("net.0.weight") is not None and \
                ck["critic"]["net.0.weight"].shape[1] != priv_dim(a.critic_more) + int(ck["size"]):
            raise SystemExit("--resume: the checkpoint's critic has another number of inputs (--critic-more)")
        old = ck.get("config") or {}
        for key, ours in (("drop_floor", a.drop_floor), ("critic_more", a.critic_more), ("margin", a.margin),
                          ("lr_decay_start", a.lr_decay_start), ("ref_kl_target", a.ref_kl_target)):
            theirs = old.get(key, V85_SETTINGS[key])
            if theirs != ours:
                raise SystemExit(f"--resume: the run used {key} = {theirs}, this call {ours}; give the same")
    ref_beta = a.ref_beta0
    if a.ref_kl_target > 0.0:
        if a.resume:
            old = ck.get("config") or {}
            a.ref = a.ref or old.get("ref")
            ref_beta = float(old.get("ref_beta_now", a.ref_beta0))
        a.ref = a.ref or a.init
        rk = torch.load(a.ref, map_location="cpu", weights_only=False)
        check_ckpt_setup(rk, SETUP, "--ref")
        if kf_dim_of(rk["model"]) != KF_DIM or int(rk["size"]) != int(ck["size"]):
            raise SystemExit("--ref must be a V8 student of the same size")
        a.ref = os.path.abspath(a.ref)
    else:
        a.ref = None
    os.makedirs(out, exist_ok=True)
    size = int(ck["size"])
    kf_dim = KF_DIM
    student = student_from_state(ck["model"], size, kf_dim)
    model = make_ac(student, a.sigma, a.critic_more).to(device)
    opt_a = torch.optim.Adam(student.base_parameters() + [model.log_std], lr=0.0)
    opt_a.add_param_group(dict(params=student.kf_parameters()))
    opt_c = torch.optim.Adam(model.critic.parameters(), lr=a.lr_critic)
    start, steps, ppo_start, ev_last = 0, 0, None, float("nan")
    if a.init:
        print(f"[ppo] actor from {os.path.abspath(a.init)}"
              + (" (its helper head is not used)" if "aux" in ck else "")
              + f"; critic NEW ({priv_dim(a.critic_more)} inputs)", flush=True)
    else:
        model.log_std.data.copy_(ck["log_std"].to(device))
        model.critic.load_state_dict(ck["critic"])
        opt_a.load_state_dict(ck["opt_actor"])
        opt_c.load_state_dict(ck["opt_critic"])
        start, steps, ppo_start, ev_last = ck["round"] + 1, ck["steps"], ck["ppo_start"], ck["ev_last"]
        print(f"[ppo] resumed {os.path.abspath(a.resume)} at round {start}", flush=True)
    print(f"[ppo] V8: setup {SETUP}; REWARD V8 {REWARD_V8}; time cost {a.time_penalty}; progress from the "
          f"{a.reward_source.upper()}; gamma {a.gamma}; noise {a.sigma}; {a.workers} workers x {a.steps} steps; "
          f"TRAIN MIX {dict(zip(mix_modes, np.round(mix_p, 3).tolist()))}; exam {4 * a.exam_n} dev + "
          f"{a.exam_shin} shin_rw every {a.exam_every} rounds; guard {a.guard:g} %"
          + (f"; critic re-warm-up {a.critic_rewarm} rounds" if a.critic_rewarm else ""), flush=True)
    print(f"[ppo] V8-5b: drop floor {a.drop_floor:g} falling to 0 at round {a.drop_floor_end}; critic inputs "
          f"{priv_dim(a.critic_more)}; margin bonus {'ON' if a.margin else 'off'}; actor lr falls to 0 from round "
          f"{a.lr_decay_start} to {a.rounds}" if a.lr_decay_start >= 0 else
          f"[ppo] V8-5b: drop floor {a.drop_floor:g}; critic inputs {priv_dim(a.critic_more)}; margin bonus "
          f"{'ON' if a.margin else 'off'}; no lr fall", flush=True)
    print(f"[ppo] V8-5c: stay close to {a.ref} (target KL {a.ref_kl_target:g}, beta now {ref_beta:g})"
          if a.ref else "[ppo] V8-5c: off (no reference)", flush=True)
    cfg = dict(vars(a), version="v8b", setup=SETUP, reward_v8=REWARD_V8,
               training_seed0=ROLL_SEED0 + SEED_PER_RUN * a.seed,
               dev_seed0=P7.DEV_SEED0, exam_shin_seed0=P7.EXAM_SHIN_SEED0, start_round=start,
               priv_dim=priv_dim(a.critic_more), ref_beta_now=ref_beta)
    cfg["version"] = "v8c" if a.ref else cfg["version"]
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)

    ctx = mp.get_context("spawn")
    cmd_qs = [ctx.Queue() for _ in range(a.workers)]
    res_q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(w, cmd_qs[w], res_q, a.renderer, a.sigma, a.seed, a.reward_source,
                                              a.train_mix, a.time_penalty, kf_dim, size, a.critic_more, a.margin,
                                              a.ref),
                         daemon=True)
             for w in range(a.workers)]
    for pr in procs:
        pr.start()
    metrics_path = os.path.join(out, "metrics.csv")
    new_csv = not os.path.exists(metrics_path)
    mf = open(metrics_path, "a", newline="")
    mw = None
    try:
        for rnd in range(start, a.rounds):
            in_warmup = ppo_start is None and (rnd < a.critic_min or
                                              (not ev_last >= a.ev_target and rnd < a.critic_max))
            if ppo_start is None and not in_warmup:
                ppo_start = rnd
                print(f"[ppo] critic warm-up done (explained variance {ev_last:.2f}); PPO from round {rnd}",
                      flush=True)
            k = 0 if ppo_start is None else rnd - ppo_start
            rewarm = rnd < start + a.critic_rewarm
            lr_a = 0.0 if (ppo_start is None or rewarm) else \
                a.lr_actor * lr_scale_at(rnd, k, a.actor_warmup, a.lr_decay_start, a.rounds)
            floor = drop_floor_at(rnd, a.drop_floor, a.drop_floor_end)
            t0 = time.time()
            sd = T6.cpu_state(model)
            for q in cmd_qs:
                q.put(("collect", sd, a.steps, floor))
            res = T6.gather(res_q, a.workers, "roll")
            t1 = time.time()
            roll = {key: np.stack([r[0][key] for r in res]) for key in res[0][0]}
            flights = [f for r in res for f in r[2]]
            adv, tgt = zip(*[PPO.gae(r[0]["reward"], r[0]["value"], r[0]["terminated"], r[0]["truncated"],
                                     r[0]["boot"], r[1], a.gamma, a.lam) for r in res])
            adv, tgt = np.stack(adv), np.stack(tgt)
            ev = PPO.explained_variance(roll["value"].ravel(), tgt.ravel())
            roll["adv"] = ((adv - adv.mean()) / (adv.std() + 1e-8)).astype(np.float32)
            roll["target"] = tgt.astype(np.float32)
            chunks = PPO.make_chunks(roll, a.chunk)
            model.train()
            train_actor = ppo_start is not None and not rewarm
            beta_used = ref_beta if a.ref else 0.0
            m = learn(model, opt_a, opt_c, chunks, a, device, train_actor=train_actor, lr_a=lr_a,
                      ref_beta=beta_used)
            if a.ref and train_actor and "kl_ref" in m:
                ref_beta = adapt_beta(ref_beta, m["kl_ref"], a.ref_kl_target)
                cfg["ref_beta_now"] = ref_beta
            model.eval()
            ev_last = ev
            n_dec = a.workers * a.steps
            steps += n_dec
            t2 = time.time()
            nf = len(flights)
            safe = sum(f["outcome"] == "success" for f in flights)
            drops = sum(f["outcome"] == "success" and f["reason"] == "drop" for f in flights)
            std = np.exp(model.clamped_log_std().detach().cpu().numpy()) * act_scale
            outs = {}
            for f in flights:
                outs[f["outcome"]] = outs.get(f["outcome"], 0) + 1
            row = dict(round=rnd, phase=("critic" if ppo_start is None else "rewarm" if rewarm else "ppo"),
                       steps=steps, flights=nf, safe_pct=round(100 * safe / nf, 1) if nf else None,
                       drop_pct=round(100 * drops / nf, 1) if nf else None,
                       hard=outs.get("hard_landing", 0),
                       unsafe=outs.get("slide_off", 0) + outs.get("tip_over", 0) + outs.get("not_still", 0),
                       crash=outs.get("crash_ground", 0) + outs.get("crash_platform", 0) + outs.get("flip", 0),
                       lost=outs.get("lost", 0), timeout=outs.get("timeout", 0),
                       shin_flights=sum(f.get("mode") == "shin_rw" for f in flights),
                       shin_safe=sum(f.get("mode") == "shin_rw" and f["outcome"] == "success" for f in flights),
                       vetoes=sum(r[3] for r in res), drop_req=sum(r[4] for r in res), floor=round(floor, 4),
                       kl_ref=round(m["kl_ref"], 4) if "kl_ref" in m else None, beta=beta_used,
                       margin=round(float(np.mean([f["margin"] for f in flights if f.get("margin") is not None])), 3)
                       if any(f.get("margin") is not None for f in flights) else None,
                       ret=round(float(np.mean([f["ret"] for f in flights])), 2) if nf else None,
                       ev=round(ev, 3), v_loss=round(m["v_loss"], 4),
                       pg_loss=round(m.get("pg_loss", 0.0), 4), kl=round(m.get("kl", 0.0), 5),
                       clipfrac=round(m.get("clipfrac", 0.0), 3), epochs=m["epochs"], kl_stop=m["kl_stop"],
                       std_vx=round(float(std[0]), 3), std_vz=round(float(std[2]), 3),
                       std_yaw_deg=round(float(np.degrees(std[3])), 2), lr_actor=lr_a,
                       t_collect=round(t1 - t0, 1), t_learn=round(t2 - t1, 1),
                       dps=round(n_dec / (t1 - t0), 0))
            if mw is None:
                mw = csv.DictWriter(mf, fieldnames=list(row))
                if new_csv:
                    mw.writeheader()
            mw.writerow(row)
            mf.flush()
            print(f"[ppo] r {rnd} {row['phase']} | steps {steps:,} | flights {nf} safe {row['safe_pct']}% "
                  f"drop {row['drop_pct']}% unsafe {row['unsafe']} hard {row['hard']} crash {row['crash']} "
                  f"lost {row['lost']} timeout {row['timeout']} drop req {row['drop_req']} veto {row['vetoes']} "
                  f"floor {floor:.3f} margin {row['margin']}"
                  + (f" | KLref {row['kl_ref']} beta {beta_used:g}" if a.ref else "")
                  + (f" (shin_rw {row['shin_safe']}/{row['shin_flights']})" if row['shin_flights'] else "")
                  + f" | ret {row['ret']} | EV {row['ev']:.2f} Vloss {row['v_loss']:.3f} | KL {row['kl']:.4f} "
                  f"clip {row['clipfrac']:.2f} ep {row['epochs']} | std vx {row['std_vx']:.3f} vz {row['std_vz']:.3f} "
                  f"| lr {lr_a:.1e} | {row['t_collect']:.0f}+{row['t_learn']:.0f} s, {row['dps']:.0f} dec/s", flush=True)
            T6.save(os.path.join(out, "last.pt"), model, opt_a, opt_c, rnd, steps, ppo_start, ev_last, cfg)
            last_round = rnd == a.rounds - 1
            if ppo_start is not None and not rewarm and ((k + 1) % a.exam_every == 0 or last_round):
                rows = P7.run_exam(cmd_qs, res_q, model, a.exam_n, a.exam_shin)
                line, k_safe = P7.exam_line(rows, rnd)
                print(line, flush=True)
                tag = f"r{rnd:04d}"
                T6.save(os.path.join(out, tag + ".pt"), model, opt_a, opt_c, rnd, steps, ppo_start, ev_last, cfg)
                with open(os.path.join(out, f"exam_{tag}.csv"), "w", newline="") as f:
                    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                    wr.writeheader()
                    wr.writerows(rows)
                n_ours = 4 * a.exam_n
                if 100.0 * k_safe / n_ours < a.guard:
                    print(f"[guard] safe {k_safe}/{n_ours} < {a.guard:g}%: STOP", flush=True)
                    break
        print(f"[done] {steps:,} steps; checkpoints in {os.path.abspath(out)}", flush=True)
    finally:
        mf.close()
        for q in cmd_qs:
            q.put(("stop",))
        for pr in procs:
            pr.join(timeout=30)


if __name__ == "__main__":
    main()
