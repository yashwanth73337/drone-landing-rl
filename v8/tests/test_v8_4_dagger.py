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


def _script_commands(tmp_path, args, stop_at=None):
    """Run the rounds script with a stand-in `python` that only writes down its arguments."""
    import subprocess
    script = os.path.abspath(os.path.join("v8", "scripts", "dagger_rounds_v8.sh"))
    bin_, log = tmp_path / "bin", tmp_path / "log.txt"
    bin_.mkdir(exist_ok=True)
    log.write_text("")
    stub = bin_ / "python"
    stub.write_text(f'#!/bin/bash\necho "$*" >> "{log}"\n'
                    f'[[ "$*" == *"--stop-check {stop_at} "* ]] && exit 3\nexit 0\n')
    stub.chmod(0o755)
    p = subprocess.run(["bash", script, *args], cwd=tmp_path, capture_output=True, text=True,
                       env=dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}"))
    return p, log.read_text().splitlines()


def test_rounds_script_commands_seed_0(tmp_path):
    """Seed 0: the commands of the first version (7 Dec), plus '--seed 0' (the default)."""
    p, cmds = _script_commands(tmp_path, ["1", "3"], stop_at=2)
    assert p.returncode == 0 and "STOP after round 2" in p.stdout
    R = "v8/results"
    want = []
    for r, prev in ((1, "v8_bc"), (2, "v8_r1")):
        data = " ".join([f"{R}/bc_data"] + [f"{R}/dagger_data/r{k}" for k in range(1, r + 1)])
        want += [f"-m v8.scripts.dagger_collect_v8 --ckpt {R}/runs/{prev}/last.pt --round {r} --workers 6 --seed 0",
                 f"-m v7.scripts.build_data_v7 --src {R}/dagger/r{r} --dst {R}/dagger_data/r{r}",
                 f"-m v8.scripts.train_bc_v8 --name v8_r{r} --init {R}/runs/{prev}/last.pt --epochs 8 --seed 0 "
                 f"--data {data}",
                 f"-m v8.scripts.eval_v8 --ckpt {R}/runs/v8_r{r}/last.pt --n 100 --workers 4",
                 f"-m v8.scripts.dagger_collect_v8 --stop-check {r} --seed 0"]
    assert cmds == want


def test_rounds_script_commands_seed_1(tmp_path):
    """Seed 1: refuses to start without its own finished BC; then touches no folder of seed 0."""
    p, cmds = _script_commands(tmp_path, ["1", "2", "1"])
    assert p.returncode == 2 and cmds == [] and "run BC of seed 1" in p.stdout
    bc = tmp_path / "v8" / "results" / "runs" / "v8_seed1_bc"
    bc.mkdir(parents=True)
    for f in ("last.pt", "dev_last_100_v8.txt"):
        (bc / f).write_text("x")
    p, cmds = _script_commands(tmp_path, ["1", "2", "1"])
    assert p.returncode == 0 and len(cmds) == 10
    assert cmds[0].startswith("-m v8.scripts.dagger_collect_v8 --ckpt v8/results/runs/v8_seed1_bc/last.pt")
    assert all("--seed 1" in c for c in cmds if "dagger_collect" in c or "train_bc" in c)
    words = " ".join(cmds).split()
    assert {w for w in words if w.startswith("v8/results/")} == {
        "v8/results/bc_data", "v8/results/runs/v8_seed1_bc/last.pt", "v8/results/runs/v8_seed1_r1/last.pt",
        "v8/results/runs/v8_seed1_r2/last.pt", "v8/results/dagger_seed1/r1", "v8/results/dagger_seed1/r2",
        "v8/results/dagger_data_seed1/r1", "v8/results/dagger_data_seed1/r2"}


def test_training_seed_names_and_flight_seeds():
    """1 Jan 2027, three chains: seed 0 as before; seeds 1, 2 have their own folders and flights."""
    from v8.scripts import dagger_collect_v8 as D
    from v8.scripts.train_ppo_v8 import train_seed
    assert D.flight_seed0() == D.flight_seed0(0) == 950000
    assert D.dagger_dir(0) == os.path.join("v8", "results", "dagger")
    assert [D.run_name(k) for k in (0, 1, 10)] == ["v8_bc", "v8_r1", "v8_r10"]
    assert D.flight_seed0(1) + D.episode_id(1, 0) == 10960000
    assert D.flight_seed0(2) + D.episode_id(10, 299) == 21050299
    assert D.dagger_dir(1) == os.path.join("v8", "results", "dagger_seed1")
    assert [D.run_name(k, 1) for k in (0, 1, 10)] == ["v8_seed1_bc", "v8_seed1_r1", "v8_seed1_r10"]
    used = [(s * 10_000_000 + 960000, s * 10_000_000 + 1050299) for s in (0, 1, 2)]       # DAgger
    used += [(train_seed(0, 0, s), train_seed(11, 99_999, s)) for s in (0, 1, 2)]         # PPO
    used += [(30000, 41499), (900000, 901199)]                                            # tests, demos
    used.sort()
    assert all(a[1] < b[0] for a, b in zip(used, used[1:]))


def test_collect_training_seed_1(chain):
    from v8.scripts.dagger_collect_v8 import main as collect
    out = str(chain / "dagger_seed1" / "r1")
    assert collect(["--ckpt", str(chain / "runs" / "bc" / "last.pt"), "--round", "1", "--flights", "2",
                    "--workers", "2", "--seed", "1", "--out", out]) == 0
    rows = list(csv.DictReader(open(os.path.join(out, "flights.csv"))))
    assert [int(r["seed"]) for r in rows] == [10960000, 10960001]
    assert [int(r["ep"]) for r in rows] == [10000, 10001]              # the ids stay the same
