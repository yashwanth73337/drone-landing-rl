"""V8-3 tests: copying training with the filter inputs (v8/scripts/train_bc_v8.py).

Run:  PYTHONPATH=$PWD PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q v8/tests/test_v8_3_bc.py
Small chain on CPU (about 2 to 4 min): record 4 flights -> build data -> train 1 short epoch ->
load the student -> fly it once with the V8 test loop. Attempts 0 and 2 fly our random driver
(the teacher kept 598/600 there): attempt 0 is a validation flight (id ending in 0), attempt 2 a
training flight; attempts 1 and 3 (shin_rw) may or may not land.
"""
import os
import shutil

import pytest
import torch


@pytest.fixture(scope="module")
def small_data(tmp_path_factory):
    from v7.scripts.build_data_v7 import main as build
    from v8.scripts.record_demos_v8 import main as record
    root = tmp_path_factory.mktemp("v8bc")
    demos, data = str(root / "demos"), str(root / "bc_data")
    record(["--attempts", "4", "--workers", "2", "--out", demos])
    build(["--src", demos, "--dst", data])
    return root, data


@pytest.fixture(scope="module")
def small_ckpt(small_data):
    from v8.scripts.train_bc_v8 import main
    root, data = small_data
    main(["--name", "t", "--data", data, "--epochs", "1", "--max-clips", "4", "--device", "cpu",
          "--runs", str(root / "runs")])
    return str(root / "runs" / "t" / "last.pt")


def test_checkpoint_is_a_v8_student(small_ckpt):
    from v7.envs.pad_kf_v7 import KF_DIM
    from v7.learn.student_v7 import kf_dim_of, load_student
    ck = torch.load(small_ckpt, map_location="cpu", weights_only=False)
    assert ck["setup"] == "v8" and ck["aux_dim"] == 11 and ck["config"]["kf_dim"] == KF_DIM == 10
    assert kf_dim_of(ck["model"]) == 10 and torch.isfinite(torch.tensor(ck["val_loss"]))
    m, _ = load_student(small_ckpt)
    move, logit, _, _ = m(torch.zeros(3, 2, 160, 256, dtype=torch.uint8), torch.zeros(3, 2, 21))
    assert move.shape == (3, 2, 4) and logit.shape == (3, 2)


def test_refuses_other_setup(small_data, tmp_path):
    from v8.scripts.train_bc_v8 import main
    _, data = small_data
    other = str(tmp_path / "other")
    shutil.copytree(data, other)
    open(os.path.join(other, "setup.txt"), "w").write("rbzk\n")
    with pytest.raises(SystemExit):
        main(["--name", "x", "--data", other, "--epochs", "1", "--max-clips", "2", "--device", "cpu",
              "--runs", str(tmp_path / "runs")])


def test_refuses_init_without_filter(small_data, small_ckpt, tmp_path):
    from v8.scripts.train_bc_v8 import main
    _, data = small_data
    ck = torch.load(small_ckpt, map_location="cpu", weights_only=False)
    ck["model"] = {k: v for k, v in ck["model"].items() if not k.startswith("kf_net.")}
    bad = str(tmp_path / "old.pt")
    torch.save(ck, bad)
    with pytest.raises(AssertionError):
        main(["--name", "y", "--data", data, "--init", bad, "--epochs", "1", "--max-clips", "2",
              "--device", "cpu", "--runs", str(tmp_path / "runs")])


def test_student_flies_in_v8_test_loop(small_ckpt):
    from v8.scripts.eval_v8 import run_task
    recs = run_task(dict(ckpt=small_ckpt, teacher=None, mode="random", seeds=[30000], device="cpu",
                         gimbal_schedule="none", blind_climb=False, setup="v8"))
    assert len(recs) == 1 and recs[0]["outcome"] in ("success", "timeout", "lost", "tip_over", "slide_off",
                                                     "crash_platform", "crash_ground", "not_still", "hard")


def test_refuses_empty_split():
    import numpy as np
    from v8.scripts.train_bc_v8 import check_split

    class Fake:
        def __init__(self, tr, va):
            self.n = dict(train=tr, val=va)

        def episodes(self, split):
            return np.arange(self.n[split])

    assert check_split(Fake(3, 1)) == (3, 1)
    for tr, va in ((0, 1), (2, 0)):
        with pytest.raises(SystemExit):
            check_split(Fake(tr, va))
