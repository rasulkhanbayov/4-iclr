#!/usr/bin/env python3
"""
Sensitivity check fixed before the main photo run (results_v2/PHOTO_CHECK.md, "Pilot 2"): the shape checks
(single object, stable size) evaluated only on the frames the projectile fit uses, i.e. from frame 0 up to the
first floor contact of the fitted track (fits.contact_index), instead of the whole clip. Everything else is
unchanged: same rescored theta_hat, R2 and second-tracker values, same thresholds, same classify().

Why: in the photo scenes the floor is drawn in perspective, and a ball that lands and rolls onto it moves below
the floor line, where the colour mask ignores pixels (validity amendment 4); its area then drops and the size
check fails although the flight before contact is clean. The labels of record keep the whole-clip rule.

Applied to the photo runs and, for a like-for-like comparison, to their structured twins (projectile clips of
main_text for the four text models, main_frame for LTX-2).

Usage:  python experiments/v2_photo_window.py [--workers 8]
Writes: results_v2/photo_window_sensitivity.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from multiprocessing import Pool

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "experiments"))

import imageio.v2 as iio
import numpy as np

from physweep.fits import contact_index
from physweep.generators import to_analysis_frames, to_analysis_rgb
from physweep.runio import load_latest
from physweep.validity import classify, shape_stats

OUT = os.path.join(os.path.dirname(CODE_DIR), "results_v2", "photo_window_sensitivity.json")
ROWS = [("photo_text", "main_text", m) for m in ("dynamicrafter", "wan22_i2v_a14b", "ltx2", "cosmos2_2b")] + \
       [("photo_frame", "main_frame", "ltx2")]


def window_label(args):
    root, rec = args
    frames = np.stack([np.asarray(f) for f in iio.get_reader(os.path.join(root, rec["video"]))])
    ana = to_analysis_frames(frames)
    rgb = to_analysis_rgb(frames) if rec.get("style") == "photo" else None
    g = rec["ground_row0"]
    k = rec.get("n_given") or 0
    cy = np.where(np.asarray(rec["blob_cy"], float) < 0, np.nan, np.asarray(rec["blob_cy"], float))
    end = max(2, k + contact_index(cy[k:], g))
    st = shape_stats(ana[:end], rgb=None if rgb is None else rgb[:end])
    lab = classify(rec["system"], st, rec["theta_hat"], rec["r2"], rec.get("cot_theta_hat"), rec.get("cot_r2"))
    return dict(clip_id=rec["clip_id"], theta=rec["theta"], split=rec["split"], scene_seed=rec["scene_seed"],
                noise_seed=rec["noise_seed"], theta_hat=rec["theta_hat"], label_whole=rec["label"],
                label_window=lab["label"], window_frames=int(end), n_frames=int(len(ana)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=os.environ.get("PHYSWEEP_OUT", os.path.join(CODE_DIR, "..", "runs")))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from v2_analyze import seed_free
    res, rows_out = {}, {}
    with Pool(a.workers) as pool:
        for photo_run, base_run, model in ROWS:
            for run in (photo_run, base_run):
                root = os.path.join(a.out_root, run, model)
                recs = [r for r in load_latest(root, prefer_rescored=True).values()
                        if "error" not in r and r["system"] == "projectile"]
                if run == base_run:     # the twins of the photo design: scene seeds 0-3, noise seeds 1000-1003
                    keys = {(r["theta"], r["scene_seed"], r["noise_seed"]) for r in rows_out[f"{photo_run}/{model}"]}
                    recs = [r for r in recs if (r["theta"], r["scene_seed"], r["noise_seed"]) in keys]
                rows = pool.map(window_label, [(root, r) for r in recs])
                rows_out[f"{run}/{model}"] = rows
                summ = {}
                for rule in ("whole", "window"):
                    valid = [r for r in rows if r[f"label_{rule}"] == "valid" and r["theta_hat"] is not None]
                    summ[rule] = dict(seed_free(valid, len(rows)),
                                      labels=dict(collections.Counter(r[f"label_{rule}"] for r in rows)))
                summ["changed"] = dict(collections.Counter(f"{r['label_whole']} -> {r['label_window']}"
                                                           for r in rows if r["label_whole"] != r["label_window"]))
                res[f"{run}/{model}"] = summ
                w, v = summ["whole"], summ["window"]
                print(f"{run:<12} {model:<16} n={len(rows)} valid whole {w['n_valid']} window {v['n_valid']}"
                      f"  beta whole {w.get('beta_in', float('nan')):.3f} {w.get('beta_in_ci')}"
                      f"  window {v.get('beta_in', float('nan')):.3f} {v.get('beta_in_ci')}  changed {summ['changed']}",
                      flush=True)
    with open(OUT, "w") as f:
        json.dump(dict(results=res, rows=rows_out), f, indent=1,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
