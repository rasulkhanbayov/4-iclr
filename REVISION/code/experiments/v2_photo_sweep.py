#!/usr/bin/env python3
"""
Sweep-level interval of the in-range slope for the photo-scene check (results_v2/PHOTO_CHECK.md, "Fixed before
data"): v2_frame_analysis.sweep_boot (resampling whole (scene seed, noise seed) sweeps, 2000 draws, seed 0) on
the valid clips of each photo row and of its structured twins (the same theta, scene and noise keys in main_text
or main_frame). A slope is called nonzero only when this interval and the clip-level interval of v2_analyze both
exclude 0.

Usage:  python experiments/v2_photo_sweep.py
Writes: results_v2/photo_sweep_ci.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "experiments"))

from physweep.runio import load_latest
from v2_frame_analysis import sweep_boot

OUT = os.path.join(os.path.dirname(CODE_DIR), "results_v2", "photo_sweep_ci.json")
ROWS = [("photo_text", "main_text", m) for m in ("dynamicrafter", "wan22_i2v_a14b", "ltx2", "cosmos2_2b")] + \
       [("photo_frame", "main_frame", "ltx2")]


def valid_rows(root, keys=None):
    recs = [r for r in load_latest(root, prefer_rescored=True).values()
            if "error" not in r and r["system"] == "projectile"]
    if keys is not None:
        recs = [r for r in recs if (r["theta"], r["scene_seed"], r["noise_seed"]) in keys]
    return recs, [r for r in recs if r["label"] == "valid" and r["theta_hat"] is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=os.environ.get("PHYSWEEP_OUT", os.path.join(CODE_DIR, "..", "runs")))
    a = ap.parse_args()
    res = {}
    for photo_run, base_run, model in ROWS:
        allp, vp = valid_rows(os.path.join(a.out_root, photo_run, model))
        keys = {(r["theta"], r["scene_seed"], r["noise_seed"]) for r in allp}
        allb, vb = valid_rows(os.path.join(a.out_root, base_run, model), keys)
        for run, alls, v in ((photo_run, allp, vp), (base_run, allb, vb)):
            n_in = sum(r["split"] == "in" for r in v)
            sweeps = len({(r["scene_seed"], r["noise_seed"]) for r in v if r["split"] == "in"})
            res[f"{run}/{model}"] = dict(n_clips=len(alls), n_valid=len(v), n_valid_in=n_in, n_sweeps_in=sweeps,
                                         sweep_ci=sweep_boot(v))
            print(f"{run:<12} {model:<16} clips {len(alls)} valid {len(v)} (in {n_in}, sweeps {sweeps}) "
                  f"sweep CI {res[f'{run}/{model}']['sweep_ci']}", flush=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
