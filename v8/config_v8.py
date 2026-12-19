"""V8 settings (7 Dec 2026, his "ok": all V8 code lives in v8/; the V7 files stay unchanged).

V8 reads the V7 settings (v7.config) but never changes them.

Setups
  "v8"   = V7's rbzk (zoom camera z60, 5 m/s^2, blind-climb rule, student rules, PadKF inputs)
           + a FASTER PadKF: jerk setting 50 m/s^3 instead of 2 (his "2 yes", 7 Dec). Why: with 2,
           the filter's pad acceleration near the pad is wrong by 2.5 to 2.8 m/s^2 on Shin's wave
           and random walk; with 50 (same marker readings, 4 flights per path, median near the pad):
           wave 2.58 -> 0.52, our random 0.18 -> 0.06, corners 0.34 -> 0.12, circle 0.29 -> 0.08.
           Full restart: no parent (PPO may not start from older checkpoints).
  "rbz", "rbzk" = the V7 setups, unchanged (built by v7.config), for comparisons only
           (V8-1 was flown in rbz).

Teachers (v8/experts/teacher_v8.py), zoom camera z60 only:
  "v8"     the V8 teacher with the TRUE pad speed and acceleration
  "v8old"  the V7 view-teacher logic with the rbz low-height lens (paired baseline)
  "v8kfa"  pad acceleration from the drone's own PadKF, speed true  (needs a filter: v8 / rbzk)
  "v8kf"   pad acceleration AND speed from the PadKF                 (needs a filter: v8 / rbzk)
DEMO_TEACHER = "v8kfa" records the V8 demonstrations (his "ok", 7 Dec: the student can copy what
it does; copying test: same results as "v8" except Shin's wave, 78 -> 26 safe, 100 -> 91 Shin rule).
"""
import v7.config as C7

# V7's own builders, kept HERE at import: v8/scripts/eval_v8.py later points v7.config.make_env /
# make_teacher (in its worker processes) to the V8 ones, and the V7 setups below must still reach
# the real V7 builder (otherwise make_env(setup="rbz") would call itself).
_V7_MAKE_ENV = getattr(C7, "_v7_original_make_env", C7.make_env)

SETUPS_V8 = {"v8": dict(C7.SETUPS["rbzk"], kf_q_jerk=50.0, parent=None)}
V7_SETUPS_USED = ("rbz", "rbzk")
KNOWN_SETUPS = tuple(SETUPS_V8) + V7_SETUPS_USED
TEACHERS_V8 = {"v8": "true", "v8old": None, "v8kfa": "kf_acc", "v8kf": "kf"}
DEMO_TEACHER = "v8kfa"


def setup_dict(setup):
    """The settings of a setup (V8's own, or the unchanged V7 one)."""
    if setup in SETUPS_V8:
        return SETUPS_V8[setup]
    assert setup in V7_SETUPS_USED, f"setup {setup!r}, expected one of {KNOWN_SETUPS}"
    return C7.SETUPS[setup]


def setup_env_kw(setup):
    """Env keywords of a setup. V8 setups: the V7 keywords of their base + the filter setting."""
    if setup in SETUPS_V8:
        S = SETUPS_V8[setup]
        kw = C7.setup_env_kw("rbzk")             # the base: camera, rules, rate, zoom, kf=True
        assert kw.get("kf") is True
        kw["kf_q_jerk"] = float(S["kf_q_jerk"])
        return kw
    assert setup in V7_SETUPS_USED, f"setup {setup!r}, expected one of {KNOWN_SETUPS}"
    return C7.setup_env_kw(setup)


def make_env(setup="v8", **kw):
    """The env of a setup: LandingEnvV8 for V8 setups, V7's make_env for rbz / rbzk.
    Other keywords pass through, but may not change a setup's own keys."""
    if setup in V7_SETUPS_USED:
        return _V7_MAKE_ENV(setup=setup, **kw)
    from v8.envs.landing_env_v8 import LandingEnvV8
    sk = setup_env_kw(setup)
    clash = sorted(k for k in kw if k in sk and kw[k] != sk[k])
    if clash:
        raise ValueError(f"setup {setup!r} fixes {clash}; do not pass them")
    base = dict(pitch_deg=C7.PITCH_DEG, rate_xy=C7.RATE_XY, v_max=C7.V_MAX)
    base.update(sk)
    base.update(kw)
    return LandingEnvV8(**base)


def make_teacher(kind, setup="v8"):
    """A V8 teacher for a setup with the zoom camera z60 (v8, rbz, rbzk)."""
    from v8.experts.teacher_v8 import TeacherV8
    from v8.baselines import pid_v8 as PID
    if PID.is_pid(kind):                  # 10 Dec: the PID baselines (pid_cam / pid_true ...)
        src = PID.parse(kind)[0]
        if src == "cam":
            assert setup_dict(setup).get("kf"), f"{kind!r} reads the PadKF: use setup v8 (or rbzk)"
        return PID.PIDV8.from_name(kind)
    assert kind in TEACHERS_V8, f"teacher {kind!r}, expected one of {tuple(TEACHERS_V8)}"
    S = setup_dict(setup)
    cam = C7.CAMERAS[S["camera"]]
    assert cam.get("lens_schedule", "none") == "z120to90" and cam["gimbal_schedule"] == "none", \
        f"the V8 teachers know only the zoom camera z60, not setup {setup!r}"
    source = TEACHERS_V8[kind]
    if source is None:
        return TeacherV8.v7_compat()
    if source != "true":
        assert S.get("kf"), f"teacher {kind!r} reads the PadKF: use setup v8 (or rbzk)"
    return TeacherV8(pad_source=source)
