"""v7 R1: build a training dataset from recorded demos or DAgger flights (26 Nov 2026).

The V6 builder (v6_drop.learn.dataset.build, unchanged) writes images.u8.npy, arrays.npz and
episodes.npz. This step runs it and then adds what the V6 builder does not know:
  extras.npz   "padacc" (3 helper targets: pad acceleration in the body frame x, y and the
               pad's turn rate, scaled; training only) and "seen" (1 if the frame gave a
               confident pad reading; used by the blind mask), row for row in the SAME order
               as arrays.npz (checked: the episode ids and step numbers must match)
  setup.txt, teacher.txt  copied from the source folder, so a built folder knows its setup
Old recordings (no padacc / seen) give no extras.npz: exactly the V6 result.

Run (repo root):
  python -m v7.scripts.build_data_v7 --src v7/results/rb/demos --dst v7/results/rb/bc_data
  python -m v7.scripts.build_data_v7 --src v7/results/rb/dagger/r1 --dst v7/results/rb/dagger_data/r1
"""
import argparse
import glob
import os
import shutil

import numpy as np

from v6_drop.learn import dataset as D6

EXTRA = ("padacc", "seen")


def source_files(src):
    return sorted(glob.glob(os.path.join(src, "demos_*.npz")) + glob.glob(os.path.join(src, "dagger_*.npz")))


def build_extras(src, dst):
    """extras.npz in the V6 builder's row order (episodes sorted by id). Returns the keys."""
    files = source_files(src)
    keys = [k for k in EXTRA if k in np.load(files[0]).files]
    if not keys:
        return []
    index = []
    for f in files:
        d = np.load(f)
        assert all(k in d.files for k in keys), f"{f}: some files lack {keys}"
        ep = d["ep"]
        starts = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
        ends = np.r_[starts[1:], len(ep)]
        index += [(int(ep[a]), f, int(a), int(b - a)) for a, b in zip(starts, ends)]
    index.sort(key=lambda x: x[0])
    out = {k: [] for k in keys + ["ep", "t"]}
    cache_f, cache = None, None
    for ep, f, a, n in index:
        if f != cache_f:
            cache, cache_f = np.load(f), f
        for k in keys + ["ep", "t"]:
            out[k].append(cache[k][a:a + n])
    out = {k: np.concatenate(v) for k, v in out.items()}
    arr = np.load(os.path.join(dst, "arrays.npz"))
    assert np.array_equal(out["ep"], arr["ep"]) and np.array_equal(out["t"], arr["t"]), \
        "extras are not in the same row order as arrays.npz"
    np.savez(os.path.join(dst, "extras.npz"), **{k: out[k] for k in keys})
    return keys


def build(src, dst):
    n, m = D6.build(src, dst)
    keys = build_extras(src, dst)
    for name in ("setup.txt", "teacher.txt"):
        if os.path.exists(os.path.join(src, name)):
            shutil.copy(os.path.join(src, name), os.path.join(dst, name))
    return n, m, keys


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build a V7 dataset (V6 builder + extras)")
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args(argv)
    if os.path.exists(os.path.join(a.dst, "arrays.npz")):
        raise SystemExit(f"{a.dst} is already built; delete it first")
    n, m, keys = build(a.src, a.dst)
    from v7.config import folder_setup
    print(f"[data] {n} samples, {m} episodes -> {os.path.abspath(a.dst)}; extras {keys or 'none'}; "
          f"setup {folder_setup(a.dst)}", flush=True)


if __name__ == "__main__":
    main()
