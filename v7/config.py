"""v7: the FIXED V7 settings (decided by Yashwanth on 20 Nov 2026 from the S2 teacher study).

  setting                     value   from
  camera (gimbal) pitch       60 deg  CHANGED 20 Nov 22:00 from 45 (his decision). S2: teacher
                                      100/100 with images at both; pad in view 64 % (60) vs 75 %
                                      (45). But the 45 deg student (BC + 3 DAgger rounds, blind
                                      mask) stayed at 0 to 1/400 on dev: near the pad a ~1 m slip
                                      puts the pad under/behind a 45 deg camera (its lower edge is
                                      13 deg short of straight down) and it never finds it again.
                                      60 deg sees straight down. The 45 deg runs stay in
                                      v7/results/{demos, bc_data, dagger*, runs/bc_v7, dagger_r*};
                                      60 deg runs go to v7/results/p60/ and runs/*_p60.
  speed-change limit          0.3 m/s per decision = 3 m/s^2   (5 m/s^2: 2 to 2.5 x tip-overs)
  pad top speed               9 m/s   (teacher 98.85 % safe on 2000 fresh flights)
  flight-time limit           60 s    (600 decisions; longest safe teacher flight 54.8 s)
  drop shield, touch          0.8 m/s shield and the drone's own touch detector when the
                                      STUDENT flies (Stage 1 rules); demos are recorded with
                                      the simulator's touch and no shield, as in V6
Every V7 script after S2 builds its env with make_env(), so the settings live in one place.

S3v (21 Nov 2026): make_teacher(kind) picks the teacher for demos, DAgger labels and the
flight diagnostic. "v7" = TeacherV7 (S2a; the default, so every earlier run reproduces);
"view" = TeacherV7View (S2', view-keeping: climbs and turns the nose to keep the pad in the
picture while far; tuned for the camera angle PITCH_DEG). Runs with the view teacher go to
v7/results/p60v/ and runs/*_p60v.

R1 (26 Nov 2026, the REBUILD of seed 0, design claude/V7_REBUILD_DESIGN_2026-11-25.md, agreed
25 Nov 23:42): one named SETUP for EVERY stage (demos, DAgger, BC/helper, PPO, tests, studies),
so a run can never mix cameras or rules again (T2 learned with a fixed 60 deg camera and the
simulator's perfect touch in demos/DAgger, but was tested with the tilt, touch detector and
shield). make_env(setup="rb") / make_teacher("view", setup="rb"). Every data folder gets
setup.txt (check_setup_file: refuses to mix) and every checkpoint stores its setup
(ckpt_setup). setup=None = exactly the old calls (old runs reproduce).
  rb   camera: 120 deg lens (ASSUMPTION, lab camera not measured), gimbal schedule chosen by
       the camera study: "w60m" (26 Nov, camera study R2/R2b, 1200 teacher flights with troubles:
       120 deg lens, 640 x 400 picture, 60 deg below 3 m, 45 deg above 6 m; long blind moments
       near the pad in 4 of 200 flights vs 52 with T2's camera; pad read far away 51 % vs 56 %;
       ~1.5 x slower rendering than 512 x 320);
       blind-climb rule (0.5 s blind after a reading below 1 m -> climb 1 m/s to 1.5 m);
       student rules (shield 0.8 + touch detector) in EVERY stage; padacc helper targets;
       view-keeping teacher for that camera (height cap 4 m: the wide lens reads markers
       about 0.6 x as far).
  Seeds (never reused): demos 700000 + attempt; DAgger 800000 + 10000 x round + i; camera
  study 36000+; dev 30000+ (paired with T2); final 40000 to 40499 untouched.
"""
from .envs import world_v7 as W7

PITCH_DEG = 60.0
RATE_XY = 0.3
V_MAX = 9.0
HORIZON = W7.HORIZON            # 600 decisions = 60 s
DROP_SHIELD = 0.8
assert HORIZON == 600
TEACHERS = ("v7", "view")

# R1: camera presets (lens deg, gimbal schedule) for the camera study; "now" = T2's camera
CAMERAS = {"now": dict(lens_deg=90.0, gimbal_schedule="h3to6"),
           "w60": dict(lens_deg=120.0, gimbal_schedule="h3to6"),
           "w70": dict(lens_deg=120.0, gimbal_schedule="k70to45"),
           "w70hr": dict(lens_deg=120.0, gimbal_schedule="k70to45", cam_size=(768, 480)),
           # R2b (26 Nov): after the camera study (w60 best near the pad, worst far), the 60 deg
           # schedule with bigger pictures
           "w60m": dict(lens_deg=120.0, gimbal_schedule="h3to6", cam_size=(640, 400)),
           "w60hr": dict(lens_deg=120.0, gimbal_schedule="h3to6", cam_size=(768, 480))}
SETUPS = {
    "rb": dict(camera="w60m", blind_climb=dict(top_m=1.5), padacc=True, view_h_max=4.0,
               demo_seed0=700000, dagger_seed0=800000),
}
# A4 (5 Dec 2026, his "sure"): rb with the speed-change limit 5 m/s^2 instead of 3 (rate_xy 0.5 m/s
# per decision; LandingEnvV7.RATE_XY_OPTIONS). Why: after a high start the drone (almost at rest)
# falls behind a fast pad while it speeds up, and the marker gets too far to read (~9 m range).
# Measured in the sim (full forward command from rest, the drone's own ~0.5 s lag included):
# extra gap until it matches the pad: 6 m/s pad 9.3 m (rb) vs 6.8 m (rb5); 8 m/s pad 15.2 m vs
# 10.7 m. Speed after 1.5 s: 2.9 vs 4.7 m/s. Shin et al.'s pads also change speed at up to
# 5 m/s^2. "parent": PPO may START (--init / --resume) from an rb checkpoint; everything
# else (eval, study, DAgger) needs an rb5 checkpoint for rb5 and refuses it elsewhere.
SETUPS["rb5"] = dict(SETUPS["rb"], rate_xy=0.5, parent="rb")
# A5 (5 Dec 2026, his "both (difficulty training + zoom)"): rb5 with a ZOOM camera: 120 deg lens at
# <= 3 m (exactly rb's view there: 60 deg tilt), zooming to 90 deg at >= 5 m, tilt fixed at 60 deg
# (= Shin et al.'s camera up high). Sandbox reading map (heights 4 to 8 m, pad 5 to 8 m ahead):
# rb 39 % -> 99 %; 8 to 11 m ahead: 3 % -> 64 %. PPO may start from an rb5 checkpoint.
CAMERAS["z60"] = dict(lens_deg=120.0, gimbal_schedule="none", cam_size=(640, 400),
                      lens_schedule="z120to90")
SETUPS["rbz"] = dict(SETUPS["rb5"], camera="z60", parent="rb5")
# A7 (6 Dec 2026, his "yes" after the Step 1 diagnostic): rbz + the PadKF filter numbers appended
# to the student's state (11 -> 21; v7/envs/pad_kf_v7.py, v7/learn/student_v7.py). Step 1 (A6, 40
# dev flights): filter speed error near the pad median 0.13 to 0.16 m/s when read; failed landings
# arrive with 0.82 m/s mismatch vs 0.47 for safe ones. PPO may start from an rbz checkpoint (the
# student is widened with the new layer at zero, so it first flies exactly like A6).
SETUPS["rbzk"] = dict(SETUPS["rbz"], kf=True, parent="rbz")


def setup_env_kw(setup, camera=None):
    """Env keywords of a setup (student rules included). camera: override the preset (study)."""
    S = SETUPS[setup]
    cam = CAMERAS[camera or S["camera"]]
    kw = dict(touch="sensor", drop_shield=DROP_SHIELD, lens_deg=cam["lens_deg"],
              gimbal_schedule=cam["gimbal_schedule"], cam_size=tuple(cam.get("cam_size", (512, 320))),
              blind_climb=S["blind_climb"], padacc=S["padacc"])
    if "rate_xy" in S:                                   # A4 (rb5); rb keeps the base 0.3
        kw["rate_xy"] = S["rate_xy"]
    if cam.get("lens_schedule", "none") != "none":      # A5 (rbz); the others keep no zoom
        kw["lens_schedule"] = cam["lens_schedule"]
    if S.get("kf"):                                      # A7 (rbzk)
        kw["kf"] = True
    return kw


def make_env(student_rules=False, setup=None, camera=None, **kw):
    """LandingEnvV7 with the fixed settings. student_rules=True adds the drop shield and the
    drone's own touch detector (how the student is tested). setup="rb" (R1): the rebuild's
    camera, rule and student rules for EVERY stage (student_rules is then always on);
    camera: another preset of CAMERAS (camera study only). Other keywords pass through, but
    may not change a setup's own keys."""
    from .envs.landing_env_v7 import LandingEnvV7
    base = dict(pitch_deg=PITCH_DEG, rate_xy=RATE_XY, v_max=V_MAX)
    if setup is not None:
        sk = setup_env_kw(setup, camera)
        clash = sorted(k for k in kw if k in sk and kw[k] != sk[k])
        if clash:
            raise ValueError(f"setup {setup!r} fixes {clash}; do not pass them")
        base.update(sk)
    else:
        assert camera is None, "camera presets need a setup"
        if student_rules:
            base.update(touch="sensor", drop_shield=DROP_SHIELD)
    base.update(kw)
    return LandingEnvV7(**base)


def make_teacher(kind="v7", setup=None, camera=None):
    """The privileged teacher: "v7" (TeacherV7, S2a) or "view" (TeacherV7View, S2', for the
    camera angle PITCH_DEG). setup (R1): the view teacher for that setup's camera."""
    if kind == "v7":
        from .experts.teacher_v7 import TeacherV7
        return TeacherV7()
    if kind == "view":
        from .experts.teacher_view_v7 import TeacherV7View
        if setup is None:
            return TeacherV7View(pitch_deg=PITCH_DEG)
        from .envs.world_v7 import GIMBAL_SCHEDULES
        cam = CAMERAS[camera or SETUPS[setup]["camera"]]
        assert cam.get("lens_schedule", "none") == "none", \
            "A5: the view teacher does not know the zoom (rbz is a PPO-only setup)"
        return TeacherV7View(pitch_deg=PITCH_DEG, lens_deg=cam["lens_deg"],
                             schedule=GIMBAL_SCHEDULES[cam["gimbal_schedule"]],
                             h_max=SETUPS[setup]["view_h_max"])
    raise ValueError(f"teacher kind {kind!r}, expected one of {TEACHERS}")


def check_setup_file(out, setup):
    """R1: one setup per data folder. Writes <out>/setup.txt ("none" for the old calls) on
    first use; refuses to add data made with another setup (a folder with data but no file =
    old data = "none")."""
    import glob
    import os
    name = setup or "none"
    path = os.path.join(out, "setup.txt")
    if os.path.exists(path):
        have = open(path).read().strip()
    elif glob.glob(os.path.join(out, "*.npz")) or glob.glob(os.path.join(out, "*.npy")):
        have = "none"
    else:
        have = None
    if have is not None and have != name:
        raise SystemExit(f"{out} holds data from setup {have!r}, not {name!r}: use another folder")
    with open(path, "w") as f:
        f.write(name + "\n")
    return name


def folder_setup(path):
    """R1: the setup of a data folder ("none" if it has no setup.txt)."""
    import os
    f = os.path.join(path, "setup.txt")
    return open(f).read().strip() if os.path.exists(f) else "none"


def ckpt_setup(ck):
    """R1: the setup a checkpoint was trained with ("none" for every older checkpoint)."""
    if ck.get("setup"):
        return ck["setup"]
    cfg = ck.get("config") or {}
    return cfg.get("setup") or "none"


def check_ckpt_setup(ck, setup, what="checkpoint", allow_parent=False):
    """R1: refuse a checkpoint from another setup (a student must fly in the setup it learned).
    A4: allow_parent=True (PPO --init / --resume only) also accepts the setup's "parent"."""
    have, want = ckpt_setup(ck), setup or "none"
    parent = (SETUPS.get(setup) or {}).get("parent") if setup else None
    if allow_parent and parent is not None and have == parent:
        return
    if have != want:
        raise SystemExit(f"{what} was trained with setup {have!r}, but this run uses {want!r}")


def check_teacher_file(out, kind):
    """One teacher per data folder. Writes <out>/teacher.txt on first use; refuses to add data
    made by a different teacher (a folder without the file = old data, made by "v7")."""
    import os
    path = os.path.join(out, "teacher.txt")
    if os.path.exists(path):
        have = open(path).read().strip()
    elif any(f.endswith(".npz") for f in os.listdir(out)):
        have = "v7"
    else:
        have = None
    if have is not None and have != kind:
        raise SystemExit(f"{out} holds data from teacher {have!r}, not {kind!r}: use another --out")
    with open(path, "w") as f:
        f.write(kind + "\n")
