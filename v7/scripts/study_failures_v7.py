"""v7 STUDY: why do the student's flights fail? (25 Nov 2026, agreed with Yashwanth)

Read-only. It changes NO training file, NO env file and NO setting. It flies a student on the
DEV test again, exactly like eval_student_v7 (same 4 paths, same seeds 30000+, same chunks of
10 flights per simulator, same env settings, deterministic student, student rules), and only
LOOKS at the simulator while it flies. Decided 25 Nov: all 400 flights (not only the failed
ones), so failed landings can be compared with safe landings, and so a new safety rule can be
checked for the good landings it would block.

What it records per flight (all horizontal numbers in the PAD frame:
  along  = the pad's travel direction (+ = ahead of the pad centre, or faster than the pad),
  across = to the pad's left (+ = left)):
  * landing events (the referee's true state):
      touch  first touch of the pad top (motors still on)
      cut    the moment the motors go off, and who cut them (drop / touch_detect / touch)
      fall   first contact after a drop (top / side / ground)
      end    crash in flight (crash_platform, crash_ground, flip), or the end of the 2 s check
    each with: offset from the pad centre, speed relative to the pad point under the drone,
    vertical speed, tilt, skid height, heading error, pad speed, pad braking/speeding (a_long),
    pad turn rate and sideways acceleration, pad phase (keep, speed up, slow down, wave,
    corner-in, corner-turn, corner-out, turn, start).
    "pre" = the same numbers one physics step (0.01 s) BEFORE the event (before the contact
    changed the speed).
  * the camera at the last decision before the cut: seen or not, how old the last confident
    reading is, the offset it shows and the relative speed it shows (two readings 0.1 s apart).
    This is what a camera-only safety rule could know.
  * lost / timeout: when and where the pad was last seen (distance, skid height, place in the
    picture), why it left the picture (top = too far ahead, bottom = under the drone, left,
    right, behind the camera, or "in the picture but not read" = too small), pad phase then,
    how long blind, drone speed vs pad speed while blind.

Reproduction check: every flight is compared with the dev file of the same checkpoint
(outcome, decisions, landed by). Numbers are only trusted if they match.

Run (repo root, venv active; ~10 to 15 min for 400 flights):
  python -m v7.scripts.study_failures_v7 --ckpt v7/results/runs/ppo_p60v_s0_true_g/r0449.pt \
      --n 100 --workers 4 --gimbal-schedule h3to6
Output next to the checkpoint (same name pattern as the dev file, "study_" instead of "dev_"):
  study_<stem>_<n>[_g<schedule>].jsonl  one line per flight (flat fields)
  study_<stem>_<n>[_g<schedule>].csv    the same, for a spreadsheet
  study_<stem>_<n>[_g<schedule>].txt    the summary tables
  study_<stem>_<n>[_g<schedule>].png    two pictures (landings at the cut; where the pad left the picture)
--summary-only re-prints the tables (and redraws the picture) from the .jsonl.
R1 (26 Nov): --setup rb studies a student of the rebuild setup (same env as its dev test).
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter

import numpy as np

from v7.scripts.eval_student_v7 import CHUNK, PATHS, SEED0

DT = 0.1                         # s, one decision
LOW_FEET = 0.5                   # m, "low": skid height under which camera speeds are collected
LANDING_ACCIDENTS = ("crash_platform", "crash_ground", "slide_off", "tip_over", "not_still",
                     "hard_landing", "flip")
LOST_KINDS = ("lost", "timeout")
RULE_SPEEDS = (0.3, 0.5, 0.7, 1.0)   # m/s, camera relative speed limits tried in the "rule" table


# ---- pure geometry (no simulator side effects) ---------------------------------------------
def to_pad(vec_xy, psi):
    """World horizontal vector -> (along, across) in the pad frame (pad heading psi)."""
    c, s = np.cos(psi), np.sin(psi)
    return float(c * vec_xy[0] + s * vec_xy[1]), float(-s * vec_xy[0] + c * vec_xy[1])


def wrap_deg(a):
    return float((a + 180.0) % 360.0 - 180.0)


def pad_pixel(cam, R, pos, target):
    """Where a world point is in the picture of a gimbal camera (u right, v down, depth).
    Same formula as Camera.project, but WITHOUT its side effect (project() rewrites the
    camera's body axes used by the marker reading)."""
    fwd, up = cam.world_axes(R)
    eye = np.asarray(pos, float) + R @ cam.mount_b
    right = np.cross(fwd, up)
    d = np.asarray(target, float) - eye
    z = float(d @ fwd)
    if z <= 1e-6:
        return None, None, z
    return float(cam.cx + cam.fx * (d @ right) / z), float(cam.cy - cam.fy * (d @ up) / z), z


def where_in_picture(u, v, z, w, h, seen):
    """Place of the pad centre relative to the picture."""
    if seen:
        return "seen"
    if u is None or z is None or z <= 0:
        return "behind"
    if v < 0:
        return "top"
    if v > h:
        return "bottom"
    if u < 0:
        return "left"
    if u > w:
        return "right"
    return "inside_not_read"


def kin(world):
    """True state at this moment, in the pad frame (simulator truth: for the study only)."""
    from v7.envs import s500
    from v7.envs.platform_v7 import PAD_TOP_Z
    s = world.true_state()
    plat = world.plat
    pos, v, R = s["pos"], s["v"], s["R"]
    off = plat.world_to_pad([pos])[0]
    vrel = v - world.pad_point_velocity(pos)
    va, vc = to_pad(vrel[:2], plat.psi)
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return dict(
        along=round(float(off[0]), 3), across=round(float(off[1]), 3),
        v_along=round(va, 3), v_across=round(vc, 3), vz=round(float(vrel[2]), 3),
        v_rel=round(float(np.hypot(va, vc)), 3),
        tilt=round(float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))), 2),
        feet=round(float(s500.lowest_z(R, pos) - PAD_TOP_Z), 3),
        head_err=round(wrap_deg(yaw - np.degrees(plat.psi)), 1),
        pad_v=round(float(plat.v), 3), pad_a=round(float(plat.a), 3),
        pad_w=round(float(np.degrees(plat.w)), 2), pad_alat=round(float(plat.v * plat.w), 3),
        phase=plat.phase, k=int(world._k))


# ---- the read-only probe ----------------------------------------------------------------
class Probe:
    """Attached to one WorldV7 for one flight. It wraps four world methods and sets the two
    hooks the world already has (step_hook, frame_hook). Every wrapper calls the original
    first or after with the SAME arguments and returns its result unchanged; the probe only
    reads the state (true_state, contact list, pad frame). It never renders, never draws a
    random number and never moves a body, so the flight is the same flight."""

    def __init__(self, world):
        self.w = world
        self.ev = {}
        self.prev = None              # kin() one physics step earlier (motors on)
        self.last = None              # kin() at the latest motors-on physics step
        self.off_last = None
        self.off_k = 0
        self._orig = {}
        for name in ("_touchdown_phase", "_hard_touch", "_flight_end"):
            self._orig[name] = getattr(world, name)
        world._touchdown_phase = self._touchdown_phase
        world._hard_touch = self._hard_touch
        world._flight_end = self._flight_end
        world.step_hook = self._step_hook
        world.frame_hook = self._frame_hook

    def detach(self):
        for name in self._orig:
            delattr(self.w, name)     # back to the class methods
        self.w.step_hook = None
        self.w.frame_hook = None

    def _mark(self, name, extra=None):
        if name in self.ev:
            return
        e = dict(now=kin(self.w), pre=self.last if self.last is not None else None)
        if extra:
            e.update(extra)
        self.ev[name] = e

    def _step_hook(self, k):
        self.prev = self.last
        self.last = kin(self.w)
        tr = self.w._tr
        if tr is not None and tr["first_k"] == k and "touch" not in self.ev:
            self.ev["touch"] = dict(now=self.last, pre=self.prev)

    def _frame_hook(self, k):
        self.off_k = k
        self.off_last = kin(self.w)
        if "fall" not in self.ev:
            kind = self.w._contact_kind()
            if kind is not None:
                self.ev["fall"] = dict(now=self.off_last, pre=None, kind=kind)

    def _touchdown_phase(self, **kw):
        self._mark("cut", dict(reason=kw.get("reason")))
        return self._orig["_touchdown_phase"](**kw)

    def _hard_touch(self, imp):
        self._mark("touch")
        self._mark("cut", dict(reason="touch"))
        return self._orig["_hard_touch"](imp)

    def _flight_end(self, outcome, count_step=True):
        if outcome not in LOST_KINDS:
            self._mark("end", dict(kind=outcome))
        return self._orig["_flight_end"](outcome, count_step=count_step)


# ---- one decision record (camera + truth), taken BEFORE each env.step -----------------------
def decision_record(env, prev_cam):
    """What the camera shows in the frame the policy is about to act on, and the truth."""
    w = env.world
    s = w.true_state()
    R, pos = s["R"], s["pos"]
    psi = w.plat.psi
    m = env.last_meas
    seen = bool(m is not None and m.ok and m.confident)
    rec = dict(seen=seen, phase=w.plat.phase, pad_v=float(w.plat.v))
    rel = s["pad_center"] - pos
    rec["d"] = float(np.hypot(rel[0], rel[1]))
    from v7.envs import s500
    from v7.envs.platform_v7 import PAD_TOP_Z
    rec["feet"] = float(s500.lowest_z(R, pos) - PAD_TOP_Z)
    rec["drone_v"] = float(np.hypot(s["v"][0], s["v"][1]))
    u, v, z = pad_pixel(w.cam, R, pos, s["pad_center"])
    rec["where"] = where_in_picture(u, v, z, w.cam.w, w.cam.h, seen)
    rec["u"], rec["v"] = u, v
    rec["pitch"] = float(w.cam.pitch_deg)
    k = kin(w)
    rec["true_along"], rec["true_across"] = k["along"], k["across"]
    rec["true_v_along"], rec["true_v_across"] = k["v_along"], k["v_across"]
    cam = None
    if seen:
        p_lvl = R @ np.asarray(m.p_body, float)          # drone -> pad centre, level world axes
        cam = -p_lvl[:2]                                 # pad centre -> drone
        rec["cam_along"], rec["cam_across"] = to_pad(cam, psi)
        if prev_cam is not None:
            va, vc = to_pad((cam - prev_cam) / DT, psi)
            rec["cam_v_along"], rec["cam_v_across"] = va, vc
    return rec, cam


# ---- one flight ------------------------------------------------------------------------
def fly(env, model, mode, seed, device):
    """The eval_student_v7 flight loop, unchanged, plus the probe and the decision records."""
    import torch
    probe = Probe(env.world)
    try:
        obs, info0 = env.reset(seed=seed, options=dict(mode=mode))
        hc, n, presses, blocks, p_max, seen, n_seen = None, 0, 0, 0, 0.0, 0, 0
        recs, prev_cam = [], None
        with torch.no_grad():
            while True:
                act, hc, p_drop = model.act(obs, hc, device)
                p_max = max(p_max, float(p_drop))
                r, cam = decision_record(env, prev_cam)
                prev_cam = cam
                r["p_drop"] = float(p_drop)
                r["press"] = int(act["drop"])
                recs.append(r)
                obs, _, term, trunc, info = env.step(act)
                n += 1
                presses += int(info.get("drop_requested", False))
                blocks += int(bool(info.get("shield_veto")))
                r["block"] = int(bool(info.get("shield_veto")))
                r["shield_pred"] = info.get("shield_pred")
                rt = info.get("reward_terms") or {}
                if rt.get("seen") is not None:
                    seen += int(bool(rt["seen"]))
                    n_seen += 1
                if term or trunc:
                    break
        # the final state after the end (lost: how far; landings: where it came to rest)
        final = kin(env.world)
    finally:
        probe.detach()
    td = info.get("touchdown") or {}
    base = dict(
        mode=mode, seed=int(seed), outcome=info["outcome"], t=int(info["t"]),
        landed_by=td.get("reason"), impact=td.get("impact"),
        pad_v_start=round(float(info["pad"]["v_start"]), 3),
        pad_v_mean=round(float(info["pad"]["v_mean"]), 3),
        pad_v_max=round(float(info["pad"]["v_max"]), 3),
        presses=presses, blocks=blocks, p_drop_max=round(p_max, 3),
        seen=round(seen / max(n_seen, 1), 3))
    return flatten(base, td, probe, recs, final)


def _put(row, prefix, k):
    if k is None:
        return
    for key, val in k.items():
        row[f"{prefix}_{key}"] = val


def flatten(base, td, probe, recs, final):
    """One flat row per flight."""
    row = dict(base)
    row["touched_before_cut"] = td.get("touched_before_cut")
    row["detect_delay_s"] = td.get("detect_delay_s")
    row["tilt_max_deg"] = td.get("tilt_max_deg")
    row["slide"] = td.get("slide")
    row["v_rel_end"] = td.get("v_rel_end")
    row["off_s"] = round(probe.off_k * 0.01, 2) if probe.off_k else None
    ev = probe.ev
    for name in ("touch", "cut", "fall", "end"):
        e = ev.get(name)
        if e is None:
            continue
        _put(row, name, e["now"])
        _put(row, f"{name}_pre", e["pre"])
        if "reason" in e:
            row[f"{name}_by"] = e["reason"]
        if "kind" in e:
            row[f"{name}_kind"] = e["kind"]
    _put(row, "rest", probe.off_last)            # last motors-off step (2 s check end)
    row["final_d"] = round(float(np.hypot(final["along"], final["across"])), 2)
    row["final_feet"] = final["feet"]
    row.update(camera_before(recs))
    row.update(blind_part(recs))
    return row


def camera_before(recs):
    """The camera at the LAST decision (the one before the end / cut), and in the last 0.5 s
    while low."""
    out = {}
    if not recs:
        return out
    r = recs[-1]
    out["last_seen"] = r["seen"]
    out["last_phase"] = r["phase"]
    out["last_feet"] = round(r["feet"], 3)
    out["last_where"] = r["where"]
    age = 0
    for q in reversed(recs):
        if q["seen"]:
            break
        age += 1
    out["cam_age_s"] = round(age * DT, 1) if age < len(recs) else None
    for key in ("cam_along", "cam_across", "cam_v_along", "cam_v_across",
                "true_along", "true_across", "true_v_along", "true_v_across"):
        if key in r:
            out[f"last_{key}"] = round(float(r[key]), 3)
    if "cam_v_along" in r:
        out["last_cam_v_rel"] = round(float(np.hypot(r["cam_v_along"], r["cam_v_across"])), 3)
    out["last_true_v_rel"] = round(float(np.hypot(r["true_v_along"], r["true_v_across"])), 3)
    low = [q for q in recs[-5:] if q["feet"] < LOW_FEET and "cam_v_along" in q]
    if low:
        out["low5_cam_v_rel_max"] = round(max(np.hypot(q["cam_v_along"], q["cam_v_across"]) for q in low), 3)
        out["low5_cam_v_across_max"] = round(max(abs(q["cam_v_across"]) for q in low), 3)
    phases = [q["phase"] for q in recs[-10:]]
    out["phase_1s_before"] = phases[0]
    out["phase_changed_last_1s"] = len(set(phases)) > 1
    return out


def blind_part(recs):
    """Last time the pad was seen and what happened after (for lost / timeout)."""
    out = {}
    idx = [i for i, q in enumerate(recs) if q["seen"]]
    out["n_seen_steps"] = len(idx)
    if not idx:
        out["last_seen_s"] = None
        return out
    i = idx[-1]
    q = recs[i]
    out["last_seen_s"] = round(i * DT, 1)
    out["blind_s"] = round((len(recs) - 1 - i) * DT, 1)
    out["ls_d"] = round(q["d"], 2)
    out["ls_feet"] = round(q["feet"], 2)
    out["ls_phase"] = q["phase"]
    out["ls_pad_v"] = round(q["pad_v"], 2)
    out["ls_drone_v"] = round(q["drone_v"], 2)
    out["ls_u"] = None if q["u"] is None else round(q["u"], 1)
    out["ls_v"] = None if q["v"] is None else round(q["v"], 1)
    out["ls_pitch"] = round(q["pitch"], 1)
    if i + 1 < len(recs):
        nxt = recs[i + 1]
        out["left_by"] = nxt["where"]
        after = recs[i + 1:]
        out["blind_pad_v_mean"] = round(float(np.mean([a["pad_v"] for a in after])), 2)
        out["blind_drone_v_mean"] = round(float(np.mean([a["drone_v"] for a in after])), 2)
        out["blind_d_max"] = round(float(max(a["d"] for a in after)), 2)
        out["blind_phases"] = ",".join(sorted(set(a["phase"] for a in after)))
        out["blind_where"] = Counter(a["where"] for a in after).most_common(1)[0][0]
    else:
        out["left_by"] = "seen_at_end"
    spells, cur = 0, False
    for q2 in recs:
        if not q2["seen"] and not cur:
            spells += 1
        cur = not q2["seen"]
    out["blind_spells"] = spells
    return out


# ---- workers -----------------------------------------------------------------------------
def run_task(task):
    """task: dict(ckpt, mode, seeds, device, gimbal_schedule). One env and one student per
    task: the same chunks and the same env call as eval_student_v7.run_task."""
    import torch
    from v6_drop.scripts.eval_student import load
    from v7.config import make_env
    torch.set_num_threads(1)
    device = task.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load(task["ckpt"], device)
    from v7.config import check_ckpt_setup
    check_ckpt_setup(ck, task.get("setup"), task["ckpt"])   # R1: a student flies in its own setup
    if task.get("setup") is not None:
        env = make_env(setup=task["setup"], renderer="egl", seed=7)
    else:
        env = make_env(student_rules=True, renderer="egl", seed=7,
                       gimbal_schedule=task.get("gimbal_schedule", "none"))
    out = []
    try:
        for seed in task["seeds"]:
            out.append(fly(env, model, task["mode"], seed, device))
    finally:
        env.close()
    return out


# ---- reproduction check ---------------------------------------------------------------------
def compare_dev(rows, dev_path):
    if not dev_path or not os.path.exists(dev_path):
        return None, []
    dev = {(r["mode"], r["seed"]): r for r in map(json.loads, open(dev_path))}
    bad = []
    for r in rows:
        d = dev.get((r["mode"], r["seed"]))
        if d is None:
            bad.append((r["mode"], r["seed"], "not in dev file", None))
            continue
        same = (d["outcome"] == r["outcome"] and d["t"] == r["t"] and d["landed_by"] == r["landed_by"])
        r["dev_outcome"] = d["outcome"]
        r["dev_match"] = bool(same)
        if not same:
            bad.append((r["mode"], r["seed"], f"dev {d['outcome']} t={d['t']} by {d['landed_by']}",
                        f"now {r['outcome']} t={r['t']} by {r['landed_by']}"))
    return dev, bad


# ---- summary ------------------------------------------------------------------------------
def _med(xs):
    xs = [x for x in xs if x is not None]
    return f"{np.median(xs):5.2f}" if xs else "    -"


def _pct(xs, q):
    xs = [x for x in xs if x is not None]
    return f"{np.percentile(xs, q):5.2f}" if xs else "    -"


def _abs(rows, key):
    return [abs(r[key]) if r.get(key) is not None else None for r in rows]


def summarize(rows, title, bad=None, dev_checked=False):
    L = [f"=== FAILURE STUDY: {title} ({len(rows)} flights) ==="]
    if dev_checked:
        L.append(f"reproduction vs the dev file: {len(rows) - len(bad)}/{len(rows)} flights match "
                 f"(outcome, decisions, landed by)")
        for b in bad[:20]:
            L.append(f"   MISMATCH {b[0]} {b[1]}: {b[2]} -> {b[3]}")
        if len(bad) > 20:
            L.append(f"   ... {len(bad) - 20} more")
    else:
        L.append("reproduction: no dev file given/found, NOT checked")
    oc = Counter(r["outcome"] for r in rows)
    L.append("outcomes: " + ", ".join(f"{k} {v}" for k, v in oc.most_common()))

    # 1. landings: success vs each accident, at the motor cut (or crash moment)
    L.append("")
    L.append("1) LANDINGS at the moment the motors went off (crash in flight: the crash moment).")
    L.append("   Median of |value|; pad frame: along = pad travel direction, across = sideways.")
    L.append("   off = distance from the pad centre [m]; v = speed relative to the pad point under the drone [m/s];")
    L.append("   vz = vertical speed [m/s]; pad_a = pad braking(-)/speeding(+) [m/s^2]; pad_w = pad turn rate [deg/s].")
    hdr = (f"   {'outcome':15s} {'n':>3s} {'|off_al|':>8s} {'|off_ac|':>8s} {'|v_al|':>7s} {'|v_ac|':>7s} "
           f"{'vz':>6s} {'tilt':>5s} {'|pad_a|':>7s} {'|pad_w|':>7s} {'|hd_err|':>8s}")
    L.append(hdr)
    groups = ["success"] + [k for k in LANDING_ACCIDENTS if oc.get(k)]
    for g in groups:
        sub = [r for r in rows if r["outcome"] == g]
        if not sub:
            continue
        a = lambda key, sub=sub: _abs_list(event_col(sub, key))      # noqa: E731
        L.append(f"   {g:15s} {len(sub):3d} {_med(a('along')):>8s} {_med(a('across')):>8s} "
                 f"{_med(a('v_along')):>7s} {_med(a('v_across')):>7s} "
                 f"{_med(event_col(sub, 'vz')):>6s} {_med(event_col(sub, 'tilt')):>5s} "
                 f"{_med(a('pad_a')):>7s} {_med(a('pad_w')):>7s} {_med(a('head_err')):>8s}")

    # 2. who cut and pad phase at the cut / crash
    L.append("")
    L.append("2) PAD PHASE at the cut / crash (rows) x outcome (columns):")
    land = [r for r in rows if r.get("cut_phase") or r.get("end_phase")]
    phases = sorted(set(r.get("cut_phase") or r.get("end_phase") for r in land))
    cols = [g for g in groups]
    L.append("   " + f"{'phase':12s}" + "".join(f"{c[:11]:>12s}" for c in cols))
    for ph in phases:
        cnt = Counter(r["outcome"] for r in land if (r.get("cut_phase") or r.get("end_phase")) == ph)
        L.append("   " + f"{ph:12s}" + "".join(f"{cnt.get(c, 0):12d}" for c in cols))
    L.append("   who cut the motors (rows) x outcome:")
    by = Counter((r.get("cut_by") or ("in-flight crash" if r.get("end_kind") else "-"), r["outcome"]) for r in land)
    for who in sorted(set(k[0] for k in by)):
        L.append("   " + f"{who:15s}" + "  ".join(f"{c} {by[(who, c)]}" for c in cols if by[(who, c)]))
    tb = [r for r in rows if r.get("cut_by") == "touch_detect"]
    if tb:
        L.append(f"   touch detector cuts: {len(tb)}; median delay first touch -> cut "
                 f"{_med([r.get('detect_delay_s') for r in tb])} s; accidents among them "
                 f"{sum(r['outcome'] != 'success' for r in tb)}")

    # 3. could a camera rule have seen it coming?
    L.append("")
    L.append("3) CAMERA at the last decision before the cut (what an onboard rule could use).")
    L.append("   cam v_rel = relative speed from two confident readings 0.1 s apart [m/s].")
    for g in groups:
        sub = [r for r in rows if r["outcome"] == g and (r.get("cut_phase") or r.get("end_phase"))]
        if not sub:
            continue
        seen = sum(bool(r.get("last_seen")) for r in sub)
        L.append(f"   {g:15s} n {len(sub):3d}  seen at last decision {seen:3d}  "
                 f"cam v_rel median {_med([r.get('last_cam_v_rel') for r in sub])} "
                 f"(p90 {_pct([r.get('last_cam_v_rel') for r in sub], 90)})  "
                 f"true v_rel median {_med([r.get('last_true_v_rel') for r in sub])}  "
                 f"cam |across| median {_med(_abs(sub, 'last_cam_across'))}  "
                 f"true |across| {_med(_abs(sub, 'last_true_across'))}")
    L.append("   A rule 'go around if the camera relative speed in the last 0.5 s (low, < 0.5 m) is above X':")
    L.append(f"   {'X m/s':>7s} {'accidents caught':>17s} {'safe landings blocked':>22s} {'no reading':>11s}")
    acc = [r for r in rows if r["outcome"] in LANDING_ACCIDENTS]
    ok = [r for r in rows if r["outcome"] == "success"]
    for x in RULE_SPEEDS:
        ca = sum((r.get("low5_cam_v_rel_max") or 0) > x for r in acc)
        cb = sum((r.get("low5_cam_v_rel_max") or 0) > x for r in ok)
        nr = sum(r.get("low5_cam_v_rel_max") is None for r in acc)
        L.append(f"   {x:7.2f} {ca:10d}/{len(acc):<6d} {cb:15d}/{len(ok):<6d} {nr:11d}")

    # 4. lost and timeout
    L.append("")
    L.append("4) LOST and TIMEOUT: when the pad was last seen and why it left the picture.")
    L.append("   left_by: top = pad too far ahead; bottom = under/behind the drone; left/right;")
    L.append("   behind = behind the camera; inside_not_read = in the picture but too small to read.")
    for g in LOST_KINDS:
        sub = [r for r in rows if r["outcome"] == g]
        if not sub:
            continue
        L.append(f"   {g}: {len(sub)} flights; by path " +
                 ", ".join(f"{m} {sum(r['mode'] == m for r in sub)}" for m in PATHS))
        L.append("     left_by: " + ", ".join(f"{k} {v}" for k, v in
                                               Counter(r.get("left_by") for r in sub).most_common()))
        L.append("     pad phase when last seen: " + ", ".join(
            f"{k} {v}" for k, v in Counter(r.get("ls_phase") for r in sub).most_common()))
        L.append(f"     last seen at [s] median {_med([r.get('last_seen_s') for r in sub])}; "
                 f"blind for [s] median {_med([r.get('blind_s') for r in sub])}; "
                 f"distance then [m] median {_med([r.get('ls_d') for r in sub])}, "
                 f"skid height {_med([r.get('ls_feet') for r in sub])} m")
        L.append(f"     while blind: pad speed median {_med([r.get('blind_pad_v_mean') for r in sub])}, "
                 f"drone speed {_med([r.get('blind_drone_v_mean') for r in sub])} m/s; "
                 f"drone slower than the pad in {sum((r.get('blind_drone_v_mean') or 0) < (r.get('blind_pad_v_mean') or 0) for r in sub)} flights; "
                 f"blind spells median {_med([r.get('blind_spells') for r in sub])}")
        if g == "timeout":
            L.append(f"     drop presses {sum(r['presses'] for r in sub)}, shield blocks "
                     f"{sum(r['blocks'] for r in sub)}; final distance median {_med([r.get('final_d') for r in sub])} m, "
                     f"skid height {_med([r.get('final_feet') for r in sub])} m")
        L.append(f"     {'path':9s} {'left_by':16s} {'n':>3s}")
        cnt = Counter((r["mode"], r.get("left_by")) for r in sub)
        for (m, lb), v in sorted(cnt.items(), key=lambda kv: (PATHS.index(kv[0][0]), -kv[1])):
            L.append(f"     {m:9s} {str(lb):16s} {v:3d}")
    return "\n".join(L)


def _abs_list(xs):
    return [abs(x) if x is not None else None for x in xs]


def event_col(rows, key):
    """Value at the motor cut, or at the in-flight crash if there was no cut."""
    out = []
    for r in rows:
        if f"cut_{key}" in r:
            out.append(r[f"cut_{key}"])
        elif f"end_{key}" in r:
            out.append(r[f"end_{key}"])
        else:
            out.append(None)
    return out


# ---- picture -----------------------------------------------------------------------------
COLORS = dict(success="#257de0", crash_platform="#f47230", slide_off="#00b894", tip_over="#f2a600",
              crash_ground="#ee7fac", not_still="#008a17", hard_landing="#6a4ce2", flip="#ec4647")
MARKERS = dict(success="o", crash_platform="s", slide_off="^", tip_over="D", crash_ground="v",
               not_still="P", hard_landing="X", flip="*")


def picture(rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    ax = axs[0]
    ax.axhspan(-0.75, 0.75, color="#efefef", zorder=0)
    for g in ["success"] + list(LANDING_ACCIDENTS):
        sub = [r for r in rows if r["outcome"] == g and r.get("cut_across") is not None]
        if not sub:
            sub = [r for r in rows if r["outcome"] == g and r.get("end_across") is not None]
            pre = "end"
        else:
            pre = "cut"
        if not sub:
            continue
        ax.scatter([r[f"{pre}_v_across"] for r in sub], [r[f"{pre}_across"] for r in sub],
                   s=22 if g == "success" else 40, c=COLORS[g], marker=MARKERS[g],
                   alpha=0.45 if g == "success" else 0.9, edgecolors="white", linewidths=0.5,
                   label=f"{g} ({len(sub)})")
    ax.set_xlabel("sideways speed relative to the pad at the cut [m/s]")
    ax.set_ylabel("sideways offset from the pad centre at the cut [m]")
    ax.set_title("Landings at the motor cut (grey band = pad half width 0.75 m)")
    ax.grid(color="#e5e5e5", lw=0.6)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, loc="best")
    ax = axs[1]
    lost = [r for r in rows if r["outcome"] in LOST_KINDS and r.get("ls_u") is not None]
    ax.add_patch(plt.Rectangle((0, 0), 512, 320, fill=False, ec="#666666", lw=1.2))
    for g, c, mk in (("lost", "#f47230", "o"), ("timeout", "#6a4ce2", "s")):
        sub = [r for r in lost if r["outcome"] == g]
        if sub:
            ax.scatter([r["ls_u"] for r in sub], [r["ls_v"] for r in sub], c=c, marker=mk, s=36,
                       edgecolors="white", linewidths=0.5, label=f"{g} ({len(sub)})")
    ax.set_xlim(-150, 662)
    ax.set_ylim(470, -150)
    ax.set_xlabel("u [pixels] (picture is 512 x 320; box = picture edge)")
    ax.set_ylabel("v [pixels] (down)")
    ax.set_title("Pad centre in the picture at the LAST confident reading")
    ax.grid(color="#e5e5e5", lw=0.6)
    if lost:
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---- main ----------------------------------------------------------------------------------
def write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=100, help="flights per path (as the dev test)")
    ap.add_argument("--paths", nargs="+", default=list(PATHS))
    ap.add_argument("--seed0", type=int, default=SEED0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--gimbal-schedule", default="none")
    ap.add_argument("--setup", default=None, help="R1: rb = the rebuild setup")
    ap.add_argument("--dev", default=None, help="dev jsonl to compare with (default: the dev file "
                                                "of this checkpoint with the same n and schedule)")
    ap.add_argument("--out", default=None, help="file name without extension")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args(argv)
    stem = os.path.splitext(os.path.basename(a.ckpt))[0]
    gs = "" if a.gimbal_schedule == "none" else f"_g{a.gimbal_schedule}"
    gs += f"_{a.setup}" if a.setup else ""
    folder = os.path.dirname(a.ckpt)
    base = a.out or os.path.join(folder, f"study_{stem}_{a.n}{gs}")
    dev_path = a.dev or os.path.join(folder, f"dev_{stem}_{a.n}{gs}.jsonl")
    title = f"{a.ckpt}, dev seeds {a.seed0}+, student rules" + (
        f", gimbal schedule {a.gimbal_schedule}" if gs else "")
    if a.summary_only:
        rows = [json.loads(x) for x in open(base + ".jsonl")]
        dev, bad = compare_dev(rows, dev_path)
        txt = summarize(rows, title, bad, dev is not None)
        print(txt)
        picture(rows, base + ".png", title)
        return rows
    import torch
    from v7.config import check_ckpt_setup
    check_ckpt_setup(torch.load(a.ckpt, map_location="cpu", weights_only=False), a.setup,
                     a.ckpt)                                  # R1: before any worker starts
    seeds = [a.seed0 + i for i in range(a.n)]
    tasks = [dict(ckpt=a.ckpt, mode=m, seeds=seeds[i:i + CHUNK], device=a.device,
                  gimbal_schedule=a.gimbal_schedule, setup=a.setup)
             for m in a.paths for i in range(0, len(seeds), CHUNK)]
    total = len(seeds) * len(a.paths)
    print(f"[study] {a.ckpt}: {total} flights, {a.workers} workers -> {base}.jsonl", flush=True)
    t0, rows = time.time(), []
    if a.workers <= 1:
        results = map(run_task, tasks)
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(a.workers)
        results = pool.imap_unordered(run_task, tasks)
    for chunk in results:
        rows += chunk
        el = time.time() - t0
        print(f"[study] {len(rows)}/{total} flights, {el / 60:.1f} min, about "
              f"{el / len(rows) * (total - len(rows)) / 60:.1f} min left", flush=True)
    if pool is not None:
        pool.close()
        pool.join()
    rows.sort(key=lambda r: (PATHS.index(r["mode"]), r["seed"]))
    dev, bad = compare_dev(rows, dev_path)
    with open(base + ".jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    write_csv(rows, base + ".csv")
    txt = summarize(rows, title, bad, dev is not None)
    open(base + ".txt", "w").write(txt + "\n")
    picture(rows, base + ".png", title)
    print(txt, flush=True)
    print(f"[study] done in {(time.time() - t0) / 60:.1f} min -> {base}.txt / .csv / .png", flush=True)
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
