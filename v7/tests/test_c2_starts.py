"""v7 Check 2 (5 Dec 2026): the eval records the start and the end of every flight.

  1. teacher, 1 flight on shin_straight + 1 on straight: the start fields are inside the
     start rules (shin: height 2 to 8 m, |yaw| <= 60 deg, offset <= 3 m per axis; ours:
     height 2 to 5 m, |yaw| <= 10 deg); end fields present; the summary has the start table
  2. the start fields do not change the flight: same outcome and time as without Check 2 is
     guaranteed by reading only (no extra random draws): the same seed flown twice gives the
     same record

Run:  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -s v7/tests/test_c2_starts.py
"""
import numpy as np

from v7.scripts import eval_student_v7 as E


def test_start_fields(tmp_path):
    shin = E.run_task(dict(ckpt=None, teacher="view", mode="shin_straight", seeds=[32000, 32001],
                           device="cpu"))
    ours = E.run_task(dict(ckpt=None, teacher="view", mode="straight", seeds=[30000],
                           device="cpu"))
    for r in shin + ours:
        print("\n ", {k: r[k] for k in ("mode", "seed", "outcome", "t", "h0", "yaw0", "d0", "tries",
                                        "d_end", "h_end", "blind_end_s")}, end="")
        for k in ("h0", "yaw0", "d0", "tries", "d_end", "h_end", "blind_end_s"):
            assert r[k] is not None, k
        assert r["d0"] <= 3.0 * np.sqrt(2) + 1e-6 and r["blind_end_s"] >= 0.0
    for r in shin:
        assert 2.0 <= r["h0"] <= 8.0 and abs(r["yaw0"]) <= 60.0
    assert 2.0 <= ours[0]["h0"] <= 5.0 and abs(ours[0]["yaw0"]) <= 10.0
    again = E.run_task(dict(ckpt=None, teacher="view", mode="shin_straight", seeds=[32000],
                            device="cpu"))
    assert again[0] == shin[0]
    txt = "\n".join(E.start_table(shin + ours))
    print("\n" + txt)
    assert "height" in txt and "|yaw|" in txt and "pad start" in txt
