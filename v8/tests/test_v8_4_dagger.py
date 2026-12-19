"""V8-4 tests: DAgger collector (v8/scripts/dagger_collect_v8.py) and the rounds script.

Run:  PYTHONPATH=$PWD PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q v8/tests/test_v8_4_dagger.py
The chain test (about 2 to 4 min on CPU): record 4 demos -> build -> train a tiny student ->
collect 2 DAgger flights with it -> build -> train 1 epoch from it on both parts.
"""
import csv
import os

import numpy as np
import pytest
import torch


def test_ids_seeds_paths():
    from v8.scripts.dagger_collect_v8 import SEED0, episode_id, mode_of
    from v8.scripts.record_demos_v8 import SEED0 as DEMO_SEED0
    assert episode_id(1, 0) == 10000 and episode_id(10, 299) == 100299
    assert SEED0 + episode_id(1, 0) == 960000                      # round 1 seeds 960000..960299
    assert SEED0 + episode_id(1, 0) > DEMO_SEED0 + 1199            # no overlap with the demos
    assert [mode_of(i) for i in (0, 9, 10, 19, 20)] == ["random", "random", "shin_rw", "shin_rw", "random"]
    val = [mode_of(i) for i in range(300) if i % 10 == 0]          # validation flights (id ending in 0)
    assert val.count("random") == val.count("shin_rw") == 15
    assert [mode_of(i) for i in range(300)].count("shin_rw") == 150


def test_stop_rule():
    from v8.scripts.dagger_collect_v8 import MAX_ROUNDS, stop_decision
    assert stop_decision([152])[0] == "CONTINUE"
    assert stop_decision([152, 200])[0] == "CONTINUE"
    assert stop_decision([152, 200, 190])[0] == "CONTINUE"            # 1 round without a gain
    assert stop_decision([152, 200, 190, 200])[0] == "STOP"           # equal is not a gain
    assert stop_decision([152, 200, 190, 210])[0] == "CONTINUE"
    assert stop_decision([152, 140, 150])[0] == "STOP"                # both below the copying student
    assert stop_decision(list(range(MAX_ROUNDS + 1)))[0] == "STOP"    # 10 rounds done


def test_dev_safe_and_stop_check(tmp_path):
    from v7.scripts.eval_student_v7 import _line
    from v8.scripts import dagger_collect_v8 as D
    runs = tmp_path / "runs"
    for name, k in (("v8_bc", 152), ("v8_r1", 180), ("v8_r2", 170)):
        recs = [{"outcome": "success"}] * k + [{"outcome": "lost"}] * (400 - k)
        (runs / name).mkdir(parents=True)
        (runs / name / "dev_last_100_v8.txt").write_text(            # the real line maker
            f"=== x ===\n{_line('random', recs[:100])}\n{_line('ALL', recs)}\n")
    assert D.dev_safe(D.dev_file(1, str(runs))) == 180
    assert D.stop_check(2, str(runs)) == "CONTINUE"


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    from v7.scripts.build_data_v7 import main as build
    from v8.scripts.record_demos_v8 import main as record
    from v8.scripts.train_bc_v8 import main as train
    root = tmp_path_factory.mktemp("v8dag")
    record(["--attempts", "4", "--workers", "2", "--out", str(root / "demos")])
    build(["--src", str(root / "demos"), "--dst", str(root / "bc_data")])
    train(["--name", "bc", "--data", str(root / "bc_data"), "--epochs", "1", "--max-clips", "4",
           "--device", "cpu", "--runs", str(root / "runs")])
    return root


def test_collect_two_flights_and_train_on_them(chain):
    from v7.scripts.build_data_v7 import main as build
    from v8.scripts.dagger_collect_v8 import main as collect
    from v8.scripts.train_bc_v8 import main as train
    root = chain
    ck = str(root / "runs" / "bc" / "last.pt")
    out = str(root / "dagger" / "r1")
    assert collect(["--ckpt", ck, "--round", "1", "--flights", "2", "--workers", "2", "--out", out]) == 0
    rows = list(csv.DictReader(open(os.path.join(out, "flights.csv"))))
    assert [int(r["seed"]) for r in rows] == [960000, 960001]
    assert {r["mode"] for r in rows} == {"random"} and all(float(r["beta"]) == 0.2 for r in rows)
    assert open(os.path.join(out, "teacher.txt")).read().strip() == "v8kfa"
    assert open(os.path.join(out, "setup.txt")).read().strip() == "v8"
    npz = sorted(f for f in os.listdir(out) if f.endswith(".npz"))
    assert npz
    z = np.load(os.path.join(out, npz[0]))
    assert z["state"].shape[1] == 21 and set(np.unique(z["flag"])) <= {0, 5}
    assert np.all(z["ep"] >= 10000)
    build(["--src", out, "--dst", str(root / "dagger_data" / "r1")])
    train(["--name", "r1", "--init", ck, "--data", str(root / "bc_data"), str(root / "dagger_data" / "r1"),
           "--epochs", "1", "--max-clips", "4", "--device", "cpu", "--runs", str(root / "runs")])
    c1 = torch.load(str(root / "runs" / "r1" / "last.pt"), map_location="cpu", weights_only=False)
    assert c1["setup"] == "v8" and len(c1["config"]["parts"]) == 2 and c1["config"]["init_aux"] is True


def test_refuses_existing_round(chain):
    from v8.scripts.dagger_collect_v8 import main as collect
    out = str(chain / "dagger" / "r1")
    with pytest.raises(SystemExit):
        collect(["--ckpt", str(chain / "runs" / "bc" / "last.pt"), "--round", "1", "--flights", "2",
                 "--workers", "1", "--out", out])


def test_rounds_script_text():
    s = open(os.path.join("v8", "scripts", "dagger_rounds_v8.sh")).read()
    assert "set -euo pipefail" in s and "--epochs 8" in s and "--stop-check" in s
    assert "v8/results/runs/v8_bc/last.pt" in s.replace("$R", "v8/results")
