"""v7 S4p: PPO for V7 (24 Nov 2026, after step R "yes R").

The Stage 1 main method (v6_drop/scripts/train_ppo.py, run ppo2a: 1497/1500 on fresh seeds)
with the V7 world. The PPO pieces are the V6 ones, unchanged (v6_drop/learn/ppo.py:
ActorCritic with the asymmetric critic V([priv, h detached]), act, gae, chunks, clipped
loss; train_ppo.learn / save / gather): gamma 0.99, lambda 0.95, 4 epochs over 32-step
chunks, clip 0.2, KL stop 0.02, critic warm-up (>= 5 rounds, until explained variance
>= 0.5, at most 20), actor lr rising 0 -> 1e-5 over 10 rounds, noise 0.2 / 0.2 / 0.05 m/s
and 3 deg/s.
What is V7 here (nothing else changes):
  env      v7.config.make_env(student_rules=True, air_drop_bonus=True): 60 deg gimbal camera,
           S500, pad up to 9 m/s with random speed changes, waves and corners, 60 s flights
           (600 decisions; a timeout bootstraps, P3), vx vy +-10 m/s, 3 m/s^2, drop shield
           0.8 m/s, the drone's own touch detector, drop bonus only for drops from the air
           (= the Stage 1 main method's rules: ppo2a used --shield 0.8 --touch sensor
           --air-drop-bonus).
  reward   v7/envs/reward_v7.py with the step R end marks (unsafe landing -8, hard landing
           -8 - 2 (impact - 1) floor -10; all else as V6).
  noise    the same PHYSICAL widths; in policy units divided by the V7 action scale
           (+-10 m/s instead of +-6), so vx/vy noise is 0.02 instead of 0.033.
  seeds    training flights 3,000,000 + 100,000 x worker + k (plan section 5); pad mode
           "random" (the random driver). Dev exams: seeds 30000+ on the four named paths,
           --exam-n flights per path, clean (no dice: move = mean, drop if chance > 0.5),
           same rules as eval_student_v7.
  start    --init: a V7 student checkpoint (e.g. dagger_p60v_r9aux/last.pt). Only its
           "model" (the flying Student) is used; a helper head ("aux") is not trained here.
  guard    --guard G: stop if a dev exam is below G % (default 10: only a collapse stops it;
           the starting student is ~31 %).
A/B 24 Nov (his choice after the dev test 263/400 and the fast-pad diagnostic):
  --reward-source true   the PROGRESS part of the reward uses the simulator's true distance and
           height instead of the camera's (reward_v7 / V6 reward source="true", built for the
           Stage 1 ablation). Why: on fast pads the pad gets ~15 m ahead and out of view; with
           the camera source the progress PAUSES while blind, so chasing straight and fast
           earns nothing over wobbling. The blind mark (-0.05) still follows the camera, the
           end marks are unchanged, and the drone still flies on the camera only (the reward
           exists only in training). Default camera = the run so far exactly.
  --critic-rewarm N      after the start or a resume, the actor is frozen for N rounds and only
           the critic learns (a new reward source changes the values the critic must predict).
           Default 0 = as before. Both A/B arms use the same N.
  --resume X --name NEW  continues checkpoint X into a NEW folder (X is not changed).
S4g 25 Nov ("yes gimbal"): --gimbal-schedule h3to6 tilts the gimbal by height (60 deg
           below 3 m, 45 deg above 6 m; v7/envs/world_v7.py GIMBAL_SCHEDULES) in training
           flights AND exams. Default none = fixed 60 deg.
R1 (26 Nov 2026, rebuild): --setup rb trains in the rebuild setup (v7.config.SETUPS: wide lens +
           gimbal schedule, blind-climb rule inside the env, shield + touch detector) in
           training flights AND exams; the --init / --resume checkpoint must come from the same
           setup (refused otherwise); the setup is saved in config.json and every checkpoint.
           Not together with --gimbal-schedule (the setup fixes the camera). The rule changes
           the action the drone flies (like the shield); PPO keeps the policy's own action and
           its log-probability, as it does for shield blocks.
A3 (4 Dec 2026, his "yes": fine-tune rb on a mix + a bigger time cost; paper plan G1):
  --train-mix random:0.5,shin_rw:0.5   pad path of each TRAINING flight, drawn with these
           weights from its own random stream (per worker; the action noise stream is not
           touched). shin_rw = Shin et al.'s random walk, their training scenario (Table I): it
           brings their start rule (2 to 8 m, yaw +-60 deg) and their 30 s limit with it
           (world_v7). Their Table V cases (shin_straight ... shin_uturn) stay TEST ONLY.
           Default random:1 = every flight "random", exactly as before.
  --time-penalty 0.03      reward time cost per step (default 0.01 = as before). Why
           (reward_v7 CORRECTION): with gamma 0.99, hovering behind the pad forever was worth
           only ~-1, so PPO tried to land only when P(safe) > ~1/3 (timeouts behind fast pads).
           With 0.03 it is ~-3 and PPO tries when P(safe) > ~1/4. Use --critic-rewarm (the
           values change).
  --exam-shin N            the exams also fly N flights of shin_rw on seeds 34000+ (not the Shin
           dev seeds 32000+, not the final 41000+). Default 0 = as before.
A4 (5 Dec 2026): --setup rb5 = rb with the 5 m/s^2 speed-change limit (v7.config). --init and
--resume may start from an rb checkpoint (the setup's "parent"); the new checkpoints are rb5.
Use --critic-rewarm (the drone answers faster, so the values change).
A5 (5 Dec 2026, his "both (difficulty training + zoom)"): --difficulty turns on DIFFICULTY LEVELS
for the TRAINING flights (exams and every test unchanged). Each training flight draws its path from
--train-mix, then a level 0..4 (LEVELS below: start height and yaw offset, random-walk strength, a
fast pad start), with weights that ADAPT every round to what the student still fails sometimes:
weight = 0.15 + 4 p (1 - p), p = smoothed safe rate (our strict rule) of that path and level
(EMA 0.05, starts at 0.5). Mastered (p ~ 1) and hopeless (p ~ 0) levels get the floor 0.15;
p = 0.5 gets 1.15. Level 2 of shin_rw is exactly Shin et al.'s training scenario. The Table V
paths stay test only. The curriculum state is saved in every checkpoint and restored on --resume.
--setup rbz (A5) = rb5 with the zoom camera (v7.config); PPO may start from an rb5 checkpoint.
A7 (6 Dec 2026): --setup rbzk = rbz + the PadKF filter numbers in the student's state (11 -> 21;
v7/learn/student_v7.py). Starting from an rbz checkpoint WIDENS the student: a new small layer for
the filter numbers starts at zero, so the first rounds fly exactly like the old student; the old
weights keep their Adam state, the new layer gets its own Adam group.
Checkpoints: v7/results/runs/<name>/last.pt every round, r<round>.pt at each exam ("model" =
the student, so eval_student_v7 reads them as they are), metrics.csv, exam_r<round>.csv.

Run (repo root; charger in; performance mode):
  nohup python -m v7.scripts.train_ppo_v7 --init v7/results/runs/dagger_p60v_r9aux/last.pt \\
        --name ppo_p60v_s0 --workers 12 --rounds 300 > v7/results/p60v/ppo_p60v_s0.log 2>&1 &
Watch:  tail -f v7/results/p60v/ppo_p60v_s0.log | grep --line-buffered -E "^\\[(ppo|exam|guard|done)"
Stop:   pkill -f "v7.scripts.train_ppo_v7"     (last.pt is kept; --resume continues)
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import time

import numpy as np

from v6_drop.scripts import train_ppo as T6

RUNS = os.path.join("v7", "results", "runs")
ROLL_SEED0 = 3_000_000
SEED_PER_WORKER = 100_000
DEV_SEED0 = 30000
PATHS = ("random", "straight", "wave", "corners")
EXAM_SHIN_SEED0 = 34000                # A3: exam seeds for shin_rw (dev 32000+, final 41000+)
EXAM_PATHS = PATHS + ("shin_rw",)


# A5: difficulty levels of TRAINING flights. h: start height range (m); yaw_deg: start yaw offset
# (+-); rw: random-walk strength (shin_rw only; scale 1 = Shin's); pad: pad START speed range m/s
# (None = the path's own draw; shin_rw is capped at its 8 m/s).
LEVELS = (
    dict(h=(2.0, 5.0), yaw_deg=10.0, rw=dict(scale=0.5), pad=None),
    dict(h=(2.0, 6.5), yaw_deg=30.0, rw=dict(scale=0.75), pad=None),
    dict(h=(2.0, 8.0), yaw_deg=60.0, rw=dict(scale=1.0), pad=None),          # = Shin's scenario
    dict(h=(4.0, 8.0), yaw_deg=60.0, rw=dict(scale=1.25), pad=(5.0, 9.0)),
    dict(h=(6.0, 8.0), yaw_deg=60.0, rw=dict(scale=1.5, w_max_deg=45.0), pad=(7.0, 9.0)),
)
CURR_FLOOR, CURR_EMA = 0.15, 0.05


class Curriculum:
    """A5: smoothed safe rate per (path, level) -> level weights per path."""

    def __init__(self, modes, state=None):
        self.modes = tuple(modes)
        self.p = {m: [0.5] * len(LEVELS) for m in self.modes}
        self.n = {m: [0] * len(LEVELS) for m in self.modes}
        if state:
            for m in self.modes:
                if m in state["p"]:
                    self.p[m] = [float(x) for x in state["p"][m]]
                    self.n[m] = [int(x) for x in state["n"][m]]

    def update(self, flights):
        for f in flights:
            m, lv = f.get("mode"), f.get("level")
            if lv is None or m not in self.p:
                continue
            ok = 1.0 if f["outcome"] == "success" else 0.0
            self.p[m][lv] += CURR_EMA * (ok - self.p[m][lv])
            self.n[m][lv] += 1

    def weights(self):
        out = {}
        for m in self.modes:
            w = np.array([CURR_FLOOR + 4.0 * q * (1.0 - q) for q in self.p[m]])
            out[m] = (w / w.sum()).tolist()
        return out

    def state(self):
        return dict(p={m: [round(x, 4) for x in v] for m, v in self.p.items()},
                    n={m: list(v) for m, v in self.n.items()})

    def line(self, rnd):
        w = self.weights()
        parts = [f"{m}: " + " ".join(f"L{i} {100 * self.p[m][i]:.0f}%/{100 * w[m][i]:.0f}%"
                                     for i in range(len(LEVELS))) for m in self.modes]
        return f"[curr] round {rnd} (safe rate / share): " + " | ".join(parts)


def flight_options(mode, level, rng):
    """A5: env.reset options of one training flight at a difficulty level (uses rng only for
    the pad start speed of levels that set one)."""
    L = LEVELS[level]
    opt = dict(mode=mode, start_cfg=dict(h=L["h"], yaw_deg=L["yaw_deg"]))
    if mode == "shin_rw":
        opt["start"] = "shin"
        opt["rw"] = dict(L["rw"])
    if L["pad"] is not None:
        lo, hi = L["pad"]
        if mode == "shin_rw":
            hi = min(hi, 8.0)
        opt["pad_speed"] = float(rng.uniform(lo, hi))
    return opt


def parse_mix(text):
    """'random:0.5,shin_rw:0.5' -> (modes tuple, probabilities array). A3."""
    from v7.envs.platform_v7 import MODES
    modes, w = [], []
    for part in text.split(","):
        m, x = part.split(":")
        m = m.strip()
        assert m in MODES or m == "shin_rw", f"{m}: training may use our 4 paths and shin_rw only"
        assert m not in modes, m
        modes.append(m)
        w.append(float(x))
    w = np.array(w, float)
    assert (w > 0).all(), text
    return tuple(modes), w / w.sum()
SIGMA = (0.2, 0.2, 0.05, 3.0)          # vx, vy, vz [m/s], yaw rate [deg/s] (V6 P4, physical)


def sigma_norm(sigma=SIGMA):
    """Noise width in the policy's units (action / V7 action scale)."""
    from v7.envs.landing_env_v7 import VXY_MAX, VZ_MAX, YAW_RATE_MAX
    scale = np.array([VXY_MAX, VXY_MAX, VZ_MAX, YAW_RATE_MAX], float)
    s = np.array([sigma[0], sigma[1], sigma[2], np.radians(sigma[3])], float)
    return s / scale


def make_env_ppo(renderer, seed=0, reward_source="camera", gimbal_schedule="none", setup=None,
                 time_penalty=None):
    from v7.config import make_env
    if setup is not None:
        assert gimbal_schedule == "none", "the setup fixes the camera"
        return make_env(setup=setup, air_drop_bonus=True, renderer=renderer, seed=seed,
                        reward_source=reward_source, time_penalty=time_penalty)
    return make_env(student_rules=True, air_drop_bonus=True, renderer=renderer, seed=seed,
                    reward_source=reward_source, gimbal_schedule=gimbal_schedule,
                    time_penalty=time_penalty)


def train_seed(w, k):
    return ROLL_SEED0 + SEED_PER_WORKER * w + k


def exam_tasks(n_per_path, n_shin=0):
    return ([(m, DEV_SEED0 + i) for m in PATHS for i in range(n_per_path)]
            + [("shin_rw", EXAM_SHIN_SEED0 + i) for i in range(n_shin)])


def fly_clean(env, student, mode, seed):
    """One clean dev flight (no dice), as eval_student_v7. Returns a row."""
    import torch
    obs, info0 = env.reset(seed=seed, options=dict(mode=mode))
    hc, n, ret, presses, blocks = None, 0, 0.0, 0, 0
    with torch.no_grad():
        while True:
            act, hc, _ = student.act(obs, hc, "cpu")
            obs, r, term, trunc, info = env.step(act)
            ret += r
            n += 1
            presses += int(info.get("drop_requested", False))
            blocks += int(bool(info.get("shield_veto")))
            if term or trunc:
                break
    td = info.get("touchdown") or {}
    fc = info.get("first_contact") or {}
    return dict(mode=mode, seed=int(seed), outcome=info["outcome"], reason=td.get("reason"),
                shin_ok=fc.get("kind") == "top",                       # A3 (Shin et al.'s rule)
                impact=None if td.get("impact") is None else round(float(td["impact"]), 3),
                touched_before_cut=td.get("touched_before_cut"), t=n, ret=round(ret, 3),
                presses=presses, blocks=blocks, pad_v_max=round(float(info["pad"]["v_max"]), 3))


# ------------------------------------------------------------------ worker process
def worker(w, cmd_q, res_q, renderer, sigma, run_seed, reward_source="camera", gimbal_schedule="none",
           setup=None, mix="random:1", time_penalty=None, difficulty=False, kf_dim=0, size=256):
    import torch
    torch.set_num_threads(1)
    from v6_drop.learn import ppo as PPO
    from v7.learn.student_v7 import ActorCriticV7, StudentV7
    model = ActorCriticV7(student=StudentV7(size, kf_dim), sigma_n=sigma_norm(sigma)).eval()
    env = make_env_ppo(renderer, reward_source=reward_source, gimbal_schedule=gimbal_schedule, setup=setup,
                       time_penalty=time_penalty)
    rng = np.random.default_rng([int(run_seed), w, 11])
    mix_modes, mix_p = parse_mix(mix)                   # A3
    rng_mix = (np.random.default_rng([int(run_seed), w, 23]) if len(mix_modes) > 1 or difficulty
               else None)
    level_w = None                                       # A5: level weights from the learner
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
                rows = [fly_clean(env, model.student, m, s) for m, s in tasks]
                need_reset = True                       # the training flight was interrupted
                res_q.put(("exam", w, rows))
                continue
            _, sd, T = msg[:3]                          # "collect" (A5: + level weights)
            if len(msg) > 3:
                level_w = msg[3]
            model.load_state_dict(sd)
            keys = ("image", "state", "priv", "move_raw", "drop", "logp", "value", "start",
                    "h", "c", "reward", "terminated", "truncated", "boot", "p_drop")
            buf = {k: [] for k in keys}
            flights, n_veto = [], 0
            for _ in range(T):
                start = 0
                if need_reset:
                    seed = train_seed(w, ep_count)
                    ep_count += 1
                    mode = (mix_modes[0] if len(mix_modes) == 1
                            else mix_modes[int(rng_mix.choice(len(mix_modes), p=mix_p))])
                    level = None
                    if difficulty:                      # A5: a level for this flight
                        lw = level_w[mode] if level_w else [1.0 / len(LEVELS)] * len(LEVELS)
                        level = int(rng_mix.choice(len(LEVELS), p=lw))
                        options = flight_options(mode, level, rng_mix)
                    else:
                        options = dict(mode=mode)
                    obs, info0 = env.reset(seed=seed, options=options)
                    hc = model.zero_hc()
                    ep = dict(seed=seed, mode=mode, level=level,
                              pad_speed=round(float(info0["pad_speed"]), 3), ret=0.0, steps=0)
                    need_reset, start = False, 1
                buf["h"].append(hc[0][0, 0].numpy().copy())
                buf["c"].append(hc[1][0, 0].numpy().copy())
                action, rec, hc = PPO.act(model, obs, hc, rng)
                for k in ("move_raw", "drop", "logp", "value", "p_drop"):
                    buf[k].append(rec[k])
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
                    flights.append(dict(ep, ret=round(ep["ret"], 3), outcome=info["outcome"],
                                        reason=td.get("reason"),
                                        impact=None if td.get("impact") is None else round(td["impact"], 3),
                                        touched_before_cut=td.get("touched_before_cut")))
                    need_reset = True
            last_value = 0.0 if need_reset else PPO.value_of(model, obs, hc)
            arrays = {k: np.asarray(v) for k, v in buf.items()}
            arrays["image"] = arrays["image"].astype(np.uint8)
            res_q.put(("roll", w, arrays, float(last_value), flights, n_veto))
    finally:
        env.close()


# ------------------------------------------------------------------ learner
def run_exam(cmd_qs, res_q, model, n_per_path, n_shin=0):
    sd = T6.cpu_state(model)
    tasks = exam_tasks(n_per_path, n_shin)
    W = len(cmd_qs)
    for w, q in enumerate(cmd_qs):
        q.put(("exam", sd, tasks[w::W]))
    rows = [r for (rs,) in T6.gather(res_q, W, "exam") for r in rs]
    return sorted(rows, key=lambda r: (EXAM_PATHS.index(r["mode"]), r["seed"]))


def exam_line(rows, rnd):
    ours = [r for r in rows if r["mode"] in PATHS]       # A3: the safe count is our 4 paths
    shin = [r for r in rows if r["mode"] == "shin_rw"]
    rows = ours
    ok = [r for r in rows if r["outcome"] == "success"]
    outs = {}
    for r in rows:
        outs[r["outcome"]] = outs.get(r["outcome"], 0) + 1
    per = " ".join(f"{m} {sum(r['outcome'] == 'success' for r in rows if r['mode'] == m)}/"
                   f"{sum(r['mode'] == m for r in rows)}" for m in PATHS)
    line = (f"[exam] round {rnd}: safe {len(ok)}/{len(rows)} ({per}); by drop "
            f"{sum(r['reason'] == 'drop' for r in ok)}, detector {sum(r['reason'] == 'touch_detect' for r in ok)}; "
            f"outcomes {outs}; return {np.mean([r['ret'] for r in rows]):.2f}")
    if shin:
        so = {}
        for r in shin:
            so[r["outcome"]] = so.get(r["outcome"], 0) + 1
        line += (f" | shin_rw safe {sum(r['outcome'] == 'success' for r in shin)}/{len(shin)}, "
                 f"top touch {sum(bool(r.get('shin_ok')) for r in shin)}/{len(shin)} {so}")
    return line, len(ok)


def main(argv=None):
    import torch
    from v6_drop.learn import ppo as PPO
    from v7.envs.landing_env_v7 import VXY_MAX, VZ_MAX, YAW_RATE_MAX
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", help="V7 student checkpoint to start the actor from")
    ap.add_argument("--resume", help="a PPO last.pt to continue")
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
    ap.add_argument("--rounds", type=int, default=300, help="total rounds incl. the critic warm-up")
    ap.add_argument("--exam-every", type=int, default=10)
    ap.add_argument("--exam-n", type=int, default=25, help="dev exam flights PER PATH (4 paths)")
    ap.add_argument("--guard", type=float, default=10.0, help="stop if a dev exam is below this %")
    ap.add_argument("--sigma", type=float, nargs=4, default=list(SIGMA))
    ap.add_argument("--reward-source", choices=["camera", "true"], default="camera",
                    help="progress from the camera (default, the run so far) or the simulator truth")
    ap.add_argument("--critic-rewarm", type=int, default=0,
                    help="rounds after start/resume with the actor frozen (critic only)")
    ap.add_argument("--gimbal-schedule", default="none", help="S4g: none (fixed 60 deg) or h3to6")
    ap.add_argument("--setup", default=None, help="R1: rb = the rebuild setup (v7.config.SETUPS)")
    ap.add_argument("--train-mix", default="random:1",
                    help="A3: pad paths of training flights with weights, e.g. random:0.5,shin_rw:0.5")
    ap.add_argument("--time-penalty", type=float, default=None,
                    help="A3: reward time cost per step (default None = 0.01, as before)")
    ap.add_argument("--exam-shin", type=int, default=0, help="A3: shin_rw exam flights (seeds 34000+)")
    ap.add_argument("--difficulty", action="store_true",
                    help="A5: adaptive difficulty levels for the training flights (LEVELS)")
    ap.add_argument("--renderer", choices=["egl", "tiny"], default="egl")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    assert (a.init is not None) + (a.resume is not None) == 1, "give exactly one of --init / --resume"
    from v7.config import SETUPS, check_ckpt_setup
    assert a.setup is None or a.setup in SETUPS, a.setup
    assert a.setup is None or a.gimbal_schedule == "none", "--setup fixes the camera: no --gimbal-schedule"
    mix_modes, mix_p = parse_mix(a.train_mix)                # A3: checked before any worker starts
    out = os.path.join(a.out_root, a.name)
    if a.init and os.path.exists(os.path.join(out, "last.pt")):
        raise SystemExit(f"{out} already has last.pt: choose another --name (or --resume)")
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(a.seed)
    device = torch.device(a.device)
    act_scale = np.array([VXY_MAX, VXY_MAX, VZ_MAX, YAW_RATE_MAX])

    from v7.envs.pad_kf_v7 import KF_DIM
    from v7.learn.student_v7 import ActorCriticV7, kf_dim_of, student_from_state
    kf_dim = KF_DIM if (a.setup and SETUPS[a.setup].get("kf")) else 0          # A7
    ck = torch.load(a.init or a.resume, map_location=device, weights_only=False)
    check_ckpt_setup(ck, a.setup, "--init" if a.init else "--resume", allow_parent=True)  # A4: rb -> rb5
    size = int(ck["size"])
    widened = bool(kf_dim) and kf_dim_of(ck["model"]) == 0
    student = student_from_state(ck["model"], size, kf_dim)
    model = ActorCriticV7(student=student, sigma_n=sigma_norm(a.sigma)).to(device)
    opt_a = torch.optim.Adam(student.base_parameters() + [model.log_std], lr=0.0)
    opt_c = torch.optim.Adam(model.critic.parameters(), lr=a.lr_critic)
    start, steps, ppo_start, ev_last = 0, 0, None, float("nan")
    if a.init:
        if kf_dim:
            opt_a.add_param_group(dict(params=student.kf_parameters()))
        print(f"[ppo] actor from {os.path.abspath(a.init)}"
              + (" (its helper head is not used)" if "aux" in ck else "")
              + (" WIDENED with the filter inputs (new layer at zero)" if widened else "") + "; critic NEW",
              flush=True)
    else:
        model.log_std.data.copy_(ck["log_std"].to(device))
        model.critic.load_state_dict(ck["critic"])
        if kf_dim and not widened:
            opt_a.add_param_group(dict(params=student.kf_parameters()))
        opt_a.load_state_dict(ck["opt_actor"])
        if widened:
            opt_a.add_param_group(dict(params=student.kf_parameters()))
            print("[ppo] student WIDENED with the filter inputs (new layer at zero: flies as before)",
                  flush=True)
        opt_c.load_state_dict(ck["opt_critic"])
        start, steps, ppo_start, ev_last = ck["round"] + 1, ck["steps"], ck["ppo_start"], ck["ev_last"]
        print(f"[ppo] resumed {os.path.abspath(a.resume)} at round {start}", flush=True)
    print(f"[ppo] V7: 60 deg camera, shield 0.8, touch sensor, air-drop bonus, step R end marks; "
          f"gamma {a.gamma}; noise {a.sigma} (policy units {np.round(sigma_norm(a.sigma), 4).tolist()}); "
          f"{a.workers} workers x {a.steps} steps; exam {4 * a.exam_n} dev flights every {a.exam_every} rounds; "
          f"guard {a.guard:g} %; progress reward from the {a.reward_source.upper()}"
          + (f"; critic re-warm-up {a.critic_rewarm} rounds (actor frozen)" if a.critic_rewarm else "")
          + (f"; GIMBAL SCHEDULE {a.gimbal_schedule}" if a.gimbal_schedule != "none" else "")
          + (f"; SETUP {a.setup} {SETUPS[a.setup]}" if a.setup else "")
          + (f"; TRAIN MIX {dict(zip(mix_modes, np.round(mix_p, 3).tolist()))}" if len(mix_modes) > 1
             or mix_modes != ("random",) else "")
          + (f"; TIME PENALTY {a.time_penalty}" if a.time_penalty is not None else "")
          + (f"; exam + {a.exam_shin} shin_rw" if a.exam_shin else "")
          + (f"; DIFFICULTY LEVELS {len(LEVELS)} (adaptive)" if a.difficulty else ""),
          flush=True)
    curr = None
    if a.difficulty:                                     # A5
        old = (ck.get("config") or {}).get("curriculum") if a.resume else None
        curr = Curriculum(mix_modes, old)
        print(f"[curr] {'restored from the checkpoint' if old else 'new'}; " + curr.line(start - 1)[7:],
              flush=True)
    cfg = dict(vars(a), version="v7", training_seed0=ROLL_SEED0, dev_seed0=DEV_SEED0, start_round=start)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)

    ctx = mp.get_context("spawn")
    cmd_qs = [ctx.Queue() for _ in range(a.workers)]
    res_q = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(w, cmd_qs[w], res_q, a.renderer, a.sigma, a.seed, a.reward_source,
                                              a.gimbal_schedule, a.setup, a.train_mix, a.time_penalty,
                                              a.difficulty, kf_dim, size),
                         daemon=True)
             for w in range(a.workers)]
    for p in procs:
        p.start()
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
            lr_a = 0.0 if (ppo_start is None or rewarm) else a.lr_actor * min(1.0, (k + 1) / a.actor_warmup)
            t0 = time.time()
            sd = T6.cpu_state(model)
            for q in cmd_qs:
                q.put(("collect", sd, a.steps) if curr is None else ("collect", sd, a.steps, curr.weights()))
            res = T6.gather(res_q, a.workers, "roll")
            t1 = time.time()
            roll = {key: np.stack([r[0][key] for r in res]) for key in res[0][0]}
            flights = [f for r in res for f in r[2]]
            if curr is not None:
                curr.update(flights)
                cfg["curriculum"] = curr.state()                 # saved in every checkpoint
            adv, tgt = zip(*[PPO.gae(r[0]["reward"], r[0]["value"], r[0]["terminated"], r[0]["truncated"],
                                     r[0]["boot"], r[1], a.gamma, a.lam) for r in res])
            adv, tgt = np.stack(adv), np.stack(tgt)
            ev = PPO.explained_variance(roll["value"].ravel(), tgt.ravel())
            roll["adv"] = ((adv - adv.mean()) / (adv.std() + 1e-8)).astype(np.float32)
            roll["target"] = tgt.astype(np.float32)
            chunks = PPO.make_chunks(roll, a.chunk)
            model.train()
            m = T6.learn(model, opt_a, opt_c, chunks, a, device,
                         train_actor=ppo_start is not None and not rewarm, lr_a=lr_a)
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
                       steps=steps,
                       flights=nf, safe_pct=round(100 * safe / nf, 1) if nf else None,
                       drop_pct=round(100 * drops / nf, 1) if nf else None,
                       hard=outs.get("hard_landing", 0),
                       unsafe=outs.get("slide_off", 0) + outs.get("tip_over", 0) + outs.get("not_still", 0),
                       lost=outs.get("lost", 0), timeout=outs.get("timeout", 0),
                       shin_flights=sum(f.get("mode") == "shin_rw" for f in flights),
                       shin_safe=sum(f.get("mode") == "shin_rw" and f["outcome"] == "success"
                                     for f in flights),
                       vetoes=sum(r[3] for r in res),
                       levels=" ".join(f"{i}:{sum(f.get('level') == i for f in flights)}"
                                       for i in range(len(LEVELS))) if curr is not None else "",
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
                  f"drop {row['drop_pct']}% unsafe {row['unsafe']} hard {row['hard']} lost {row['lost']} "
                  f"timeout {row['timeout']} veto {row['vetoes']}"
                  + (f" (shin_rw {row['shin_safe']}/{row['shin_flights']})" if row['shin_flights'] else "")
                  + f" | ret {row['ret']} | EV {row['ev']:.2f} "
                  f"Vloss {row['v_loss']:.3f} | KL {row['kl']:.4f} clip {row['clipfrac']:.2f} ep {row['epochs']} | "
                  f"std vx {row['std_vx']:.3f} vz {row['std_vz']:.3f} | lr {lr_a:.1e} | "
                  f"{row['t_collect']:.0f}+{row['t_learn']:.0f} s, {row['dps']:.0f} dec/s", flush=True)
            T6.save(os.path.join(out, "last.pt"), model, opt_a, opt_c, rnd, steps, ppo_start, ev_last, cfg)
            last_round = rnd == a.rounds - 1
            if ppo_start is not None and not rewarm and ((k + 1) % a.exam_every == 0 or last_round):
                rows = run_exam(cmd_qs, res_q, model, a.exam_n, a.exam_shin)
                line, k_safe = exam_line(rows, rnd)
                print(line, flush=True)
                if curr is not None:
                    print(curr.line(rnd), flush=True)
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
        for p in procs:
            p.join(timeout=30)


if __name__ == "__main__":
    main()
