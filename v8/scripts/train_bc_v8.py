"""V8-3: behaviour cloning (copying the teacher) WITH THE HELPER TASK, and the student has the
filter inputs FROM THE START (7 Dec 2026, his OK on the V8-3 plan).

Same as v7/scripts/train_aux_v7.py (its loss, helper head, epoch loop and data reader are
IMPORTED, not copied, not changed), with one difference:
  student   StudentV7(size, kf_dim=10) (v7/learn/student_v7.py): the 11 old state numbers go to
            the memory as before; the 10 PadKF numbers go through kf_net and are ADDED to the
            picture features. V7 added this net only at PPO time (A7) and PPO did not learn to
            use it; V8 trains it from the first step by copying the teacher.
            (kf_net's last layer starts at zero and its output is x10, KF_GAIN, as in V7: the
            same student type is needed later by the V7 test loop and by PPO. The gradient
            limit (norm 1.0) of the V7 epoch loop applies to all weights.)
  helper    11 targets: priv (8: pad position / velocity relative to the drone, pad speed,
            height) + padacc (3: pad acceleration x, y and turn rate); weight 0.1 (V7 value)
  data      V8 only: every data part must come from setup v8 (setup.txt) and have the filter
            numbers (state width 21)
Settings of the V8-3 run (V7 rebuild values): 20 epochs, --blind-mask 3, lr 3e-4, batch 16 clips,
size 256, seed 0. --init: only a V8 checkpoint (same size and filter inputs; DAgger rounds).

Run (repo root; charger in; performance mode):
  python -m v7.scripts.build_data_v7 --src v8/results/demos --dst v8/results/bc_data
  nohup python -m v8.scripts.train_bc_v8 --name v8_bc --data v8/results/bc_data \\
        > v8/results/v8_bc.log 2>&1 &
Watch:  tail -f v8/results/v8_bc.log | grep --line-buffered "^\\[bc8"
Stop:   pkill -f "v8.scripts.train_bc_v8"
Output: v8/results/runs/<name>/: last.pt, best.pt, log.csv, config.json
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from v6_drop.learn.student import STATE_DIM, n_params
from v6_drop.scripts import train_bc as B6
from v7.envs.pad_kf_v7 import KF_DIM
from v7.learn.student_v7 import StudentV7, kf_dim_of
from v7.scripts import train_aux_v7 as A7
from v7.scripts import train_bc_v7 as T7

RESULTS = os.path.join("v8", "results")
V8_SETUPS = ("v8",)


def check_data(demos):
    """V8 data only: one V8 setup, the filter numbers in the state, the helper extras."""
    if demos.setup not in V8_SETUPS:
        raise SystemExit(f"data from setup {demos.setup!r}: V8 training needs setup {V8_SETUPS}")
    width = int(demos.a["state"].shape[1])
    if width != STATE_DIM + KF_DIM:
        raise SystemExit(f"state width {width}, expected {STATE_DIM + KF_DIM} (11 + {KF_DIM} filter numbers)")
    if "padacc" not in demos.a:
        raise SystemExit("data without padacc (helper targets): build it with v7.scripts.build_data_v7")


def check_split(demos):
    """Both parts need flights (validation = attempt id ending in 0, about 10 %, V6 rule)."""
    n_tr, n_va = len(demos.episodes("train")), len(demos.episodes("val"))
    if n_tr == 0 or n_va == 0:
        raise SystemExit(f"{n_tr} training and {n_va} validation flights: need at least 1 of each "
                         f"(validation = attempt id ending in 0)")
    return n_tr, n_va


def main(argv=None):
    T7.use_v7_numbers()
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="v8_bc")
    ap.add_argument("--data", nargs="+", default=[os.path.join(RESULTS, "bc_data")])
    ap.add_argument("--init", default=None, help="a V8 checkpoint to continue from (DAgger)")
    ap.add_argument("--blind-mask", type=float, default=3.0,
                    help="no loss (move, drop, helper) after this many s without the pad in view")
    ap.add_argument("--aux-weight", type=float, default=A7.AUX_W)
    ap.add_argument("--low-weight", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16, help="clips per batch")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-clips", type=int, default=0, help="tests only: limit clips per epoch")
    ap.add_argument("--runs", default=os.path.join(RESULTS, "runs"), help="tests: output root")
    a = ap.parse_args(argv)
    out = os.path.join(a.runs, a.name)
    if os.path.exists(os.path.join(out, "last.pt")):
        raise SystemExit(f"{out} already has last.pt: choose another --name")
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    demos = T7.DemosV7(a.data, blind_s=a.blind_mask)
    check_data(demos)
    check_split(demos)
    os.makedirs(out, exist_ok=True)
    if a.max_clips:
        full = demos.clip_starts
        demos.clip_starts = lambda split, r: full(split, r)[:a.max_clips]
    model = StudentV7(a.size, kf_dim=KF_DIM).to(a.device)
    aux_dim = A7.PRIV_DIM + 3
    aux = A7.AuxHead(a.size, aux_dim).to(a.device)
    init_aux = False
    if a.init:
        from v7.config import check_ckpt_setup
        ck0 = torch.load(a.init, map_location=a.device, weights_only=False)
        assert ck0["size"] == a.size, f"--init has size {ck0['size']}, --size is {a.size}"
        assert kf_dim_of(ck0["model"]) == KF_DIM, "--init must be a V8 student (with the filter inputs)"
        check_ckpt_setup(ck0, demos.setup, "--init")
        model.load_state_dict(ck0["model"])
        if "aux" in ck0 and int(ck0.get("aux_dim", A7.PRIV_DIM)) == aux_dim:
            aux.load_state_dict(ck0["aux"])
            init_aux = True
    opt = torch.optim.Adam(list(model.parameters()) + list(aux.parameters()), lr=a.lr)
    amp = (not a.no_amp) and a.device.startswith("cuda")
    masked = None if demos.known is None else round(float(1.0 - demos.known.mean()), 4)
    cfg = dict(vars(a), setup=demos.setup, aux_dim=aux_dim, kf_dim=KF_DIM, version="V8",
               n_params=n_params(model), n_params_aux=n_params(aux), amp=amp,
               drop_weight=B6.DROP_WEIGHT, low_h=B6.LOW_H, init_aux=init_aux, masked_share=masked,
               drop_labels=int(demos.a["drop"].sum()),
               train_episodes=int(len(demos.episodes("train"))), val_episodes=int(len(demos.episodes("val"))),
               parts=[dict(path=os.path.abspath(p), samples=n, episodes=m) for p, n, m in demos.part_sizes])
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    print(f"[bc8] {a.name}: student {cfg['n_params']:,} (filter inputs {KF_DIM}) + helper head "
          f"{cfg['n_params_aux']:,} parameters, device {a.device}, amp {amp}, helper weight "
          f"{a.aux_weight:g} ({aux_dim} targets), setup {demos.setup}, train/val episodes "
          f"{cfg['train_episodes']}/{cfg['val_episodes']}"
          + (f", start from {a.init}" + (" (with its helper head)" if init_aux else " (new helper head)")
             if a.init else ""), flush=True)
    for p, n, m in demos.part_sizes:
        print(f"[bc8]   data {p}: {n:,} samples, {m} episodes", flush=True)
    if masked is not None:
        print(f"[bc8]   blind mask: no loss on steps with the pad out of view > {a.blind_mask:g} s: "
              f"{100 * masked:.1f}% of all steps", flush=True)
    best = float("inf")
    log_path = os.path.join(out, "log.csv")
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        tr = A7.run_epoch(model, aux, demos, "train", rng, a.batch, a.device, amp, a.aux_weight, opt,
                          a.low_weight)
        va = A7.run_epoch(model, aux, demos, "val", np.random.default_rng(12345), a.batch, a.device,
                          amp, a.aux_weight, low_weight=a.low_weight)
        val_loss = va["loss_move"] + B6.DROP_COEF * va["loss_drop"]       # as V7: picks best.pt
        kf_w = float(model.kf_net[-1].weight.abs().max().item())
        row = dict(epoch=ep, sec=round(time.time() - t0, 1), kf_last_layer_max_weight=round(kf_w, 5),
                   **{f"train_{k}": round(v, 5) for k, v in tr.items()},
                   **{f"val_{k}": round(v, 5) for k, v in va.items()})
        new = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            if new:
                wr.writeheader()
            wr.writerow(row)
        ck = dict(model=model.state_dict(), aux=aux.state_dict(), size=a.size, epoch=ep,
                  val_loss=val_loss, config=cfg, setup=demos.setup, aux_dim=aux_dim)
        torch.save(ck, os.path.join(out, "last.pt"))
        tag = ""
        if val_loss < best:
            best = val_loss
            torch.save(ck, os.path.join(out, "best.pt"))
            tag = "  * best"
        print(f"[bc8] epoch {ep:2d}/{a.epochs} {row['sec']:5.0f} s | train move {tr['loss_move']:.4f} "
              f"drop {tr['loss_drop']:.4f} helper {tr['loss_aux']:.4f} | val move {va['loss_move']:.4f} "
              f"drop {va['loss_drop']:.4f} helper {va['loss_aux']:.4f} | "
              f"val MAE vx {va['move_mae_vx']:.2f} vy {va['move_mae_vy']:.2f} vz {va['move_mae_vz']:.2f} m/s "
              f"| val drop recall {100 * va['drop_recall']:.0f}% false {100 * va['false_drop']:.2f}% "
              f"| filter net max weight {kf_w:.4f}{tag}", flush=True)
        print(f"[bc8]   helper val error: rel vel x {va['aux_mae_vel_x']:.2f} y {va['aux_mae_vel_y']:.2f} "
              f"m/s | pad speed {va['aux_mae_pad_speed']:.2f} m/s | pad acc x {va['aux_mae_pad_acc_x']:.2f} "
              f"y {va['aux_mae_pad_acc_y']:.2f} m/s^2 | height {va['aux_mae_height']:.2f} m", flush=True)
    print(f"[bc8] done; best val loss {best:.4f} -> {os.path.abspath(out)}/best.pt", flush=True)


if __name__ == "__main__":
    main()
