"""V8 film tests (v8/scripts/film_v8.py).

Run:  PYTHONPATH=$PWD PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q v8/tests/test_v8_film.py
"""
import json
import os

import cv2
import numpy as np


def _rec(mode, seed, outcome, t, impact, shin_ok=True):
    return dict(mode=mode, seed=seed, outcome=outcome, t=t, impact=impact, shin_ok=shin_ok)


def test_pick_rule():
    from v8.scripts.film_v8 import pick_flights
    recs = [_rec("wave", 1, "success", 50, 0.30), _rec("wave", 2, "success", 80, 0.25),
            _rec("wave", 3, "success", 60, 0.26), _rec("wave", 4, "success", 200, 0.26),
            _rec("wave", 5, "tip_over", 90, 0.4), _rec("wave", 6, "timeout", 300, None),
            _rec("wave", 7, "timeout", 300, None), _rec("wave", 8, "lost", 40, None, shin_ok=False),
            _rec("wave", 9, "lost", 40, None, shin_ok=False), _rec("wave", 10, "lost", 40, None, shin_ok=False),
            _rec("straight", 1, "success", 50, 0.3), _rec("straight", 2, "lost", 30, None, shin_ok=False)]
    # wave safe: median t 70, median impact 0.26; flights with t <= 70: seeds 1 (0.30) and 3 (0.26) -> 3.
    # wave fail: touched-but-not-safe = 1 tip_over, 2 timeouts -> timeout, lowest seed 6 (lost: not touched).
    # straight: no touched failure -> no fail video.
    assert pick_flights(recs, ["wave", "straight"]) == [("wave", 3, "safe"), ("wave", 6, "fail"),
                                                        ("straight", 1, "safe")]


def test_chunk_seeds():
    from v8.scripts.film_v8 import chunk_seeds
    assert chunk_seeds(41016, 41000) == list(range(41010, 41017))
    assert chunk_seeds(40000, 40000) == [40000]
    assert chunk_seeds(40019, 40000) == list(range(40010, 40020))
    assert chunk_seeds(40020, 40000) == [40020]


def test_compare():
    from v8.scripts.film_v8 import compare
    ref = json.loads(json.dumps(dict(a=0.1 + 0.2, b=None, c="x")))
    assert compare(dict(a=0.1 + 0.2, b=None, c="x"), ref) == {}
    assert compare(dict(a=0.3, b=None, c="x"), ref) == {"a": (0.1 + 0.2, 0.3)}


def test_grid_only_on_ground():
    from v8.scripts.film_v8 import ChaseCamera, grid_on_ground
    cam = ChaseCamera(w=64, h=40)
    eye, target = np.array([0.0, 0.0, 2.0]), np.array([40.0, 0.0, 0.0])
    x, y, t = cam.ground_xy(eye, target)
    assert np.isfinite(t[-1]).all() and not np.isfinite(t[0]).any()    # bottom row: ground; top: sky
    bgr = np.full((40, 64, 3), 200, np.uint8)
    ground = np.zeros((40, 64), bool)
    ground[20:] = True
    out = grid_on_ground(bgr, ground, x, y, t)
    assert out.dtype == np.uint8 and out.shape == bgr.shape
    assert (out[:20] == 200).all()                                      # not ground: unchanged
    assert (out[20:] < 200).any() and (out[20:] <= 200).all()           # ground: only darkened


def test_filming_changes_nothing_end_to_end(tmp_path):
    """The final test's loop flies seeds 40000 and 40001 in one env (no film); film_v8 then films
    flight 40001 (flying 40000 first, as the chunk rule says): its record must be the same (MATCH),
    and the video, the list and the reel must be written."""
    from v8.scripts import eval_v8 as E8
    from v8.scripts import film_v8 as F
    recs = E8.run_task(dict(ckpt=None, teacher="v8kfa", mode="straight", seeds=[40000, 40001], device="cpu",
                            gimbal_schedule="none", blind_climb=False, setup="v8"))
    final = tmp_path / "final"
    final.mkdir()
    with open(final / "t_ours_500.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    out = tmp_path / "videos"
    lines = F.main(["--name", "t", "--teacher", "v8kfa", "--flights", "straight:40001", "--final-dir",
                    str(final), "--out", str(out), "--device", "cpu", "--reel"])
    assert len(lines) == 1 and "  MATCH  " in lines[0], lines
    mp4 = out / "t_straight_40001_pick.mp4"
    assert mp4.exists() and (out / "videos_t.txt").exists() and (out / "reel_t.mp4").exists()
    cap = cv2.VideoCapture(str(mp4))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, fr = cap.read()
    cap.release()
    assert ok and fr.shape[:2] == (F.H, F.W)
    assert n > int((F.TITLE_S + F.END_S) * F.FPS) + recs[1]["t"] * 10 // F.STEP_EVERY - 5
