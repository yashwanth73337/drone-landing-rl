"""V8-2 tests: the V8 demonstration recorder (v8/scripts/record_demos_v8.py).

Run:  PYTHONPATH=$PWD PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q v8/tests/test_v8_2_demos.py
The last test records 4 real attempts with pictures (about 1 to 2 min).
"""
import csv
import glob
import os

import numpy as np


def test_phases_keep_v7_codes():
    from v7.scripts.record_demos_v7 import PHASES
    from v8.scripts.record_demos_v8 import PHASES_V8
    assert PHASES_V8[:len(PHASES)] == PHASES               # old codes keep their meaning
    assert {"level", "hold", "timed"} <= set(PHASES_V8)
    assert len(set(PHASES_V8)) == len(PHASES_V8) and len(PHASES_V8) < 256


def test_teacher_phases_all_known():
    """Every phase name in the V8 teacher's act() (any quoted word on a line about the phase)
    is in PHASES_V8, so the recorder never meets an unknown phase."""
    import inspect
    import re
    from v8.experts import teacher_v8
    from v8.scripts.record_demos_v8 import PHASES_V8
    lines = [ln for ln in inspect.getsource(teacher_v8.TeacherV8.act).splitlines() if "phase" in ln]
    names = {w for ln in lines for w in re.findall(r'"([a-z-]+)"', ln)}
    assert {"hover", "glide", "follow", "go-around", "wait", "hold", "timed", "abort", "level", "drop"} <= names
    assert names <= set(PHASES_V8), names - set(PHASES_V8)


def test_training_paths_and_seeds():
    from v8.scripts.record_demos_v8 import MODES, SEED0, mode_of
    from v7.envs.platform_v7 import TEST_MODES
    assert MODES == ("random", "shin_rw") and SEED0 == 900000
    assert [mode_of(e) for e in range(4)] == ["random", "shin_rw", "random", "shin_rw"]
    test_only = set(TEST_MODES) - {"shin_rw"}            # Shin's Table V cases
    assert test_only and not (test_only & set(MODES))


def test_record_four_attempts(tmp_path):
    """4 real attempts (seeds 900000..900003) in setup v8 with teacher v8kfa."""
    from v8.scripts.record_demos_v8 import main
    out = str(tmp_path / "demos")
    txt = main(["--attempts", "4", "--workers", "2", "--out", out])
    assert open(os.path.join(out, "teacher.txt")).read().strip() == "v8kfa"
    assert open(os.path.join(out, "setup.txt")).read().strip() == "v8"
    rows = list(csv.DictReader(open(os.path.join(out, "episodes.csv"))))
    assert [int(r["seed"]) for r in rows] == [900000, 900001, 900002, 900003]
    assert [r["mode"] for r in rows] == ["random", "shin_rw", "random", "shin_rw"]
    assert "V8 demonstrations" in txt and "CHECK:" in txt
    kept = sum(int(r["kept"]) for r in rows)
    files = glob.glob(os.path.join(out, "demos_*.npz"))
    if kept:
        z = np.load(files[0])
        assert z["state"].shape[1] == 21 and z["padacc"].shape[1] == 3
        assert z["image"].dtype == np.uint8 and len(z["seen"]) == len(z["t"]) == len(z["ep"])
        assert int(z["phase"].max()) < 10
    else:
        assert not files
