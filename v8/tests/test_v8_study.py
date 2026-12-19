"""V8 failure study tests (v8/scripts/study_failures_v8.py).

Run:  PYTHONPATH=$PWD PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q v8/tests/test_v8_study.py
A tiny student (4 demos, 1 epoch) flies 2 dev flights with eval_v8 on our path and 2 on shin_rw;
the study flies the same flights and must reproduce them exactly (outcome, decisions, landed by).
"""
import json
import os

import pytest


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from v7.scripts.build_data_v7 import main as build
    from v8.scripts.record_demos_v8 import main as record
    from v8.scripts.train_bc_v8 import main as train
    root = tmp_path_factory.mktemp("v8study")
    record(["--attempts", "4", "--workers", "2", "--out", str(root / "demos")])
    build(["--src", str(root / "demos"), "--dst", str(root / "bc_data")])
    train(["--name", "bc", "--data", str(root / "bc_data"), "--epochs", "1", "--max-clips", "4",
           "--device", "cpu", "--runs", str(root / "runs")])
    return str(root / "runs" / "bc" / "last.pt")


@pytest.mark.parametrize("suite,paths,seed0", [("ours", ["corners"], None), ("shin", ["shin_rw"], 34000)])
def test_study_reproduces_dev(tiny, suite, paths, seed0):
    from v8.scripts.eval_v8 import main as dev
    from v8.scripts.study_failures_v8 import main as study
    extra = ["--seed0", str(seed0)] if seed0 is not None else []
    common = ["--ckpt", tiny, "--suite", suite, "--paths", *paths, "--n", "2", "--workers", "1",
              "--device", "cpu"] + extra
    dev(common)
    rows = study(common)
    assert len(rows) == 2 and all(r["dev_match"] for r in rows), [(r["outcome"], r.get("dev_outcome")) for r in rows]
    folder = os.path.dirname(tiny)
    tail = "_v8" + ("_shin_s34000" if suite == "shin" else "")
    for ext in (".jsonl", ".csv", ".txt", ".png"):
        assert os.path.exists(os.path.join(folder, f"study_last_2{tail}{ext}"))
    r = json.loads(open(os.path.join(folder, f"study_last_2{tail}.jsonl")).readline())
    assert r["mode"] == paths[0] and r["seed"] == (seed0 or 30000)
