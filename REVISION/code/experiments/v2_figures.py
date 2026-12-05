#!/usr/bin/env python3
"""
Step 10: figures from real generated frames (review items T1/M3: the v1 paper showed no frame; N3/K4: the
v1 figures were AI-drawn or unreadable). CPU only; needs matplotlib (envs/fig, see env/fig.pip-freeze.txt).
Redrawn 2026-12-03 at the authors' request, each after one figure of a closely related paper (named in the
section comments below; layout and style only, every image and number is ours).

  teaser    (a) the request read literally (simulator) and the generated clip, low / Earth / high g, one model and
            seed pair, as faded strobes at equal times; (b) median recovered g vs requested g, every model.
  pipeline  request -> generators -> simulated and generated filmstrips -> track, validity, fit, sweep.
  scenes    the simulator's own clip for three values of each system's parameter (structured style) and the
            middle value in the shaded style, as vertical strips of frames at equal times.
  trackers  every valid clip on which the blob tracker and CoTracker3 disagree: both tracks, both estimates.
  failures  one example per validity failure: the simulator reference and the generated clip at equal times,
            the components the shape check counts, and the check's evidence and label.
  photo     photo scenes: the four rooms, three clips of one model as strobes, median g_hat vs g.
  frame     frame-implied channel (run main_frame): simulator and generated frames of the most faithful model,
            median g_hat in the frame vs text channel, pair-mode timing against the true and constant-speed
            motion, and the scene-duration window (needs results_v2/window_sensitivity_clips.jsonl).

Every clip shown is chosen by a fixed rule (stated in SELECTION below and in each caption), not by eye. The
chosen clip ids and every number printed on a figure are written to figures/figures_manifest.json, so the
captions can be checked against the data (and registered in reproduce_numbers.py).

Usage:  python experiments/v2_figures.py [teaser pipeline scenes trackers failures photo frame]   (default: all)
Writes: <REVISION>/figures/fig_<name>.pdf and .png, figures/figures_manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "experiments"))

import imageio.v2 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.transforms import offset_copy
from PIL import Image

from physweep import render as R
from physweep.conditioning import render_ground_truth
from physweep.fits import contact_index
from physweep.runio import load_latest, raw_files

REV = os.path.dirname(CODE_DIR)
FIGDIR = os.environ.get("PHYSWEEP_FIGDIR", os.path.join(REV, "figures"))   # override: previews
OUT_ROOT = os.environ.get("PHYSWEEP_OUT", os.path.join(REV, "runs"))
RUN = "main_text"
SIZE = 256                                       # analysis frames: centre square crop, 256 x 256 (generators.py)
W_IN = 5.6                                       # inches: text width of the preprint (all figures full width)
MODEL_NAMES = {
    "cogvideox": "CogVideoX-5B", "cogvideox15_i2v": "CogVideoX1.5-5B", "cosmos2_2b": "Cosmos-Predict2-2B",
    "dynamicrafter": "DynamiCrafter", "hunyuan15_i2v": "HunyuanVideo-1.5", "ltx": "LTX-Video",
    "ltx2": "LTX-2", "wan22_i2v_a14b": "Wan2.2-I2V-A14B", "wan22_ti2v_5b": "Wan2.2-TI2V-5B"}
SYSTEM_NAMES = {"projectile": "projectile", "bouncing_ball": "bouncing ball", "inclined_slide": "inclined slide"}
SELECTION = {
    "teaser_model": "the model with the most valid projectile clips in main_text",
    "teaser_seeds": "the first (scene seed, noise seed), in seed order, at which g = 1.6, 9.8 and 25 are all valid",
    "teaser_callout": "range of the median g_hat of every model but the one whose medians spread most (max - min)",
    "multiple_objects": "invalid_shape with a multiple/missing-object failure: most components in a frame",
    "unstable_size": "invalid_shape with only a size failure: largest area ratio to frame 0",
    "camera": "invalid_camera: largest floor-line shift",
    "static": "invalid_static: smallest maximum displacement",
    "fit": "invalid_fit with a clean single object of stable size, tracked in >= 95% of frames: lowest R^2",
    "failure_reference": "the simulator for the same system, parameter and scene seed at the clip's own times; "
                         "projectile: the first frame's ball dropped from rest (free_fall), because the "
                         "projectile simulator's launch speed depends on the clip length",
    "trackers": "all valid clips whose second tracker disagrees, ordered by relative difference of the two "
                "estimates (the first five shown)",
    "scenes": "scene seed 0; three values per system (low, middle, high of the v1 grid) and the middle value shaded",
    "photo_clips": "photo_text, Wan2.2-I2V-A14B: the first (scene seed, noise seed), in seed order, at which g = 1.6, "
                   "9.8 and 25 are all valid",
    "pipeline": "the teaser's g = 1.6 clip (Wan2.2-I2V-A14B, main_text, scene seed 0, noise seed 1000)",
    "no_frames": "models whose generated frames are not shown (HunyuanVideo-1.5, LTX-2) are never picked for the "
                 "failure figure; in the tracker figure their clip is drawn on our input frame; in the frame figure "
                 "the ball is redrawn by our renderer at the positions tracked in the clip",
}
# No figure shows these models' generated frames (their numbers are reported as for every model).
# HunyuanVideo-1.5 (2026-12-04): the Tencent Hunyuan Community License does not cover the EU, the UK or South Korea,
# and its Sec. 5(c) forbids displaying outputs outside that territory.
# LTX-2 (2026-12-05, authors' decision): a precaution until its licence terms for this use are confirmed.
NO_FRAMES = {"hunyuan15_i2v", "ltx2"}
STYLE = {"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
         "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 7,
         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
         "ytick.major.size": 2.5, "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300}
plt.rcParams.update(STYLE)
# one colour and marker per model, the same in every figure
MSTYLE = {"cogvideox": ("#3aa39b", "^"), "cogvideox15_i2v": ("#2f6db5", "v"), "cosmos2_2b": ("#707070", "p"),
          "dynamicrafter": ("#e07b39", "o"), "hunyuan15_i2v": ("#8a5cc2", "D"), "ltx": ("#7fb8e0", "s"),
          "ltx2": ("#1b3f73", "h"), "wan22_i2v_a14b": ("#c2408c", "<"), "wan22_ti2v_5b": ("#c9a227", ">")}
WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


# --------------------------------------------------------------------------- data helpers

def records(model, run=RUN):
    mdir = os.path.join(OUT_ROOT, run, model)
    return list(load_latest(mdir, prefer_rescored=True).values()) if os.path.isdir(mdir) and raw_files(mdir) else []


def models(run=RUN):
    root = os.path.join(OUT_ROOT, run)
    return sorted(m for m in os.listdir(root) if os.path.isdir(os.path.join(root, m)) and raw_files(os.path.join(root, m)))


def is_valid(r):
    return "error" not in r and r.get("label") == "valid" and r.get("theta_hat") is not None


def track(r, key):
    v = r.get(key)
    return None if v is None else np.where(np.asarray(v, float) < 0, np.nan, np.asarray(v, float))


def frames_rgb(r, run=RUN):
    """The clip's frames in analysis coordinates: centre square crop resized to 256 x 256, RGB."""
    path = os.path.join(OUT_ROOT, run, r["model"], r["video"])
    out = []
    for f in iio.get_reader(path):
        f = np.asarray(f)[..., :3]
        h, w = f.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        out.append(np.asarray(Image.fromarray(f[y0:y0 + s, x0:x0 + s]).resize((SIZE, SIZE), Image.BILINEAR)))
    return np.stack(out)


def fitted_window(r):
    cy = track(r, "blob_cy")
    k0 = r.get("n_given") or 0
    if r["system"] in ("projectile", "inclined_slide") and cy is not None:
        return k0, max(k0 + 2, contact_index(cy, r["ground_row0"]))
    return k0, r["n_frames_out"]


def label_name(m):
    return MODEL_NAMES.get(m, m)


def num(v, d=2):
    """Number with a typographic minus sign."""
    return f"{v:.{d}f}".replace("-", "\u2212")


def medians(rs, grid, valid_only=True):
    out = []
    for g in grid:
        v = [r["theta_hat"] for r in rs if (is_valid(r) if valid_only else True) and r["theta"] == g]
        out.append(float(np.median(v)) if len(v) >= 2 else np.nan)
    return out


def free_fall(scene_seed, g, times, style="structured"):
    """Frames of the request read literally: the conditioning frame's ball dropped from rest under g (the renderer's
    40 px per metre), resting on the floor after contact. Returns frames, y(t) and the contact time."""
    from physweep import render as R
    from physweep.validity import centroid_track_above, shape_stats
    f0 = render_ground_truth("projectile", g, scene_seed, style)[:1]
    cx, cy = centroid_track_above(f0, shape_stats(f0)["ground_row0"])
    y_floor = R.GROUND_Y - R.DISK_RADIUS
    t = np.asarray(times, float)
    y = np.minimum(cy[0] + 0.5 * g * R.PX_PER_M * t ** 2, y_floor)
    fr = R._render_positions(np.c_[np.full_like(y, cx[0]), y], style, R._scene_with_shadow(style), seed=scene_seed)
    return np.repeat(fr[..., None], 3, axis=3), float(cx[0]), y, float(np.sqrt(2 * (y_floor - cy[0]) / (g * R.PX_PER_M)))


SYM = {"projectile": "g", "bouncing_ball": "e", "inclined_slide": "\\mu"}


COORD_LABEL = {"projectile": "height (px)", "bouncing_ball": "height (px)", "inclined_slide": "along slope (px)"}


def fit_coordinate(system, cx, cy, ground_row):
    """The coordinate the fit reads theta from: height above the floor, or distance along the slope."""
    if system == "inclined_slide":
        from physweep.design import load_cfg
        a = np.deg2rad(load_cfg()["systems"]["inclined_slide"]["incline_deg"])
        return (cx - cx[0]) * np.cos(a) + (cy - cy[0]) * np.sin(a)
    return ground_row - cy


def pick_failures():
    allr = [dict(r, model=m) for m in models() if m not in NO_FRAMES for r in records(m) if "error" not in r]
    sel = {}

    def best(cands, key):
        cands = [r for r in cands if np.isfinite(key(r))]
        return max(cands, key=lambda r: (key(r), r["clip_id"])) if cands else None

    shape = [r for r in allr if r["label"] == "invalid_shape"]
    sel["multiple_objects"] = best([r for r in shape if "multiple_or_missing_objects" in r["shape_fail_reasons"]],
                                   lambda r: r["max_components"])
    sel["unstable_size"] = best([r for r in shape if r["shape_fail_reasons"] == ["unstable_size"]],
                                lambda r: r["max_area_ratio"])
    sel["camera"] = best([r for r in allr if r["label"] == "invalid_camera"], lambda r: r["ground_row_shift"])
    sel["static"] = best([r for r in allr if r["label"] == "invalid_static"], lambda r: -r["max_displacement_px"])

    def clean(r):
        cy = track(r, "blob_cy")
        return (r["label"] == "invalid_fit" and r["single_object_ok"] and r["stable_size_ok"] and cy is not None
                and np.isfinite(cy).mean() >= 0.95 and r.get("r2") is not None)
    sel["fit"] = best([r for r in allr if clean(r)], lambda r: -r["r2"])
    return sel


def describe(kind, r):
    return {"multiple_objects": f"up to {r['max_components']} objects in a frame",
            "unstable_size": f"object area up to {r['max_area_ratio']:.1f}x frame 0",
            "camera": f"floor line moves {r['ground_row_shift']} px",
            "static": f"ball moves at most {r['max_displacement_px']:.1f} px",
            "fit": f"fit R$^2$ = {r['r2']:.2f}"}[kind]


FAIL_TITLE = {"multiple_objects": "invalid_shape (extra objects)", "unstable_size": "invalid_shape (object grows)",
              "camera": "invalid_camera", "static": "invalid_static", "fit": "invalid_fit"}


FAIL_SHOW = {"multiple_objects": ("invalid_shape", "extra objects"), "unstable_size": ("invalid_shape", "ball grows"),
             "camera": ("invalid_camera", "camera moves"), "static": ("invalid_static", "no motion"),
             "fit": ("invalid_fit", "motion does not fit")}


def same_window_estimates(r, ends, dt):
    """Both trackers fitted on the SAME frames (up to the earlier of the two contact frames), to separate a
    tracking difference from a difference in where each tracker detects floor contact."""
    from physweep.fits import fit_theta
    k = min(ends.values())
    est = {}
    for key, name in (("blob", "blob"), ("cot", "cotracker")):
        x, y = track(r, f"{key}_cx"), track(r, f"{key}_cy")
        if r["system"] in ("projectile", "inclined_slide"):
            hat, _ = fit_theta(r["system"], x[:k], y[:k], dt, ground_row=None)
        else:
            hat, _ = fit_theta(r["system"], x, y, dt, ground_row=r["ground_row0"])
        est[f"same_window_{name}"] = float(hat) if np.isfinite(hat) else None
    return est


def faded_strobe(fr, idx, thr=40):
    """Faded strobe for textured backgrounds (a per-pixel minimum would merge the ball with dark texture): the
    background is the median of the chosen frames; each frame's changed pixels are pasted over it with opacity
    rising from 0.2 (earliest) to 1 (latest)."""
    st = fr[idx].astype(float)
    bg = np.median(st, axis=0)
    out = bg.copy()
    for k, f in enumerate(st):
        m = np.abs(f - bg).max(axis=-1) > thr
        al = 0.2 + 0.8 * k / max(len(st) - 1, 1)
        out[m] = (1 - al) * out[m] + al * f[m]
    return out.clip(0, 255).astype(np.uint8)


FRAME_RUN = "main_frame"
FRAME_MODELS = ("ltx2", "cosmos2_2b", "dynamicrafter", "wan22_i2v_a14b")
FRAME_MODE = {"ltx2": "prefix", "cosmos2_2b": "prefix", "dynamicrafter": "pair", "wan22_i2v_a14b": "pair"}
SELECTION.update({
    "frame_model": "frame channel: the model with the largest in-range slope on valid projectile clips",
    "frame_seeds": "as for the teaser: first (scene seed, noise seed) at which g = 1.6, 9.8 and 25 are all valid",
    "frame_pair": "pair mode: every valid projectile clip at g = 15 (highest in-range g), scene seed 0",
})


# --------------------------------------------------------------------------- style helpers
# Colours of "Motion Without State" (MWS; Li et al. 2026), used across the figures.
NAVY, SPINE, SUB = "#232b3d", "#3a4254", "#4d566a"           # MWS ink, spines, secondary labels
CARD, CARD_EC, BANDC = "#eef1f6", "#d9dee7", "#e7ecf3"      # MWS pale containers and bands
MAG = "#9c2f66"                                             # MWS call-out colour
GEN, GEN_FILL = "#724ab2", "#ece3f8"                        # MWS "generated" purple
REL = "#8fb5e3"                                             # MWS release-height blue


def options():
    """experiments/v2_figure_options.py (frame and track helpers). Imported here, not at the top, because it
    imports this module; it sets its own rcParams, so ours are applied again afterwards."""
    import v2_figure_options as FO
    plt.rcParams.update(STYLE)
    return FO


def lighten(c, f):
    from matplotlib.colors import to_rgb
    return tuple(f + (1 - f) * v for v in to_rgb(c))


def letter(fig, x, y, ch, title, fs=8.5):
    fig.text(x, y, ch, fontsize=fs + 1, fontweight="bold", fontstyle="italic", va="baseline", ha="left", color=NAVY)
    fig.text(x, y, title, fontsize=fs, va="baseline", ha="left", color=NAVY,
             transform=offset_copy(fig.transFigure, fig=fig, x=fs * 1.05, units="points"))


def off(ax):
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def rounded_image(ax, im, crop, r=6, ec=None, lw=0.6, full=(0, SIZE, SIZE, 0)):
    """Image drawn in its own pixel coordinates (full = extent of the whole frame), shown only inside the crop
    (x0, x1, y1, y0), clipped to a rounded rectangle (MWS tiles)."""
    h = ax.imshow(im, extent=full, interpolation="bilinear", zorder=1)
    x0, x1, y1, y0 = crop
    p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                       transform=ax.transData, fc="none", ec=ec or "none", lw=lw, zorder=4)
    ax.add_patch(p)
    h.set_clip_path(p)
    ax.set_xlim(x0, x1), ax.set_ylim(y1, y0)
    off(ax)
    return h


def glossy(ax, x, y, m, ms=4.2, hollow=False, zorder=5):
    """MWS marker: drop shadow, light fill with a darker edge, small white highlight."""
    c, mk = MSTYLE[m]
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    tr = offset_copy(ax.transData, fig=ax.figure, x=0.45, y=-0.45, units="points")
    ax.plot(x, y, ls="none", marker=mk, ms=ms, mfc=NAVY, mec="none", alpha=0.2, transform=tr, zorder=zorder - 1,
            clip_on=False)
    ax.plot(x, y, ls="none", marker=mk, ms=ms, mfc="white" if hollow else lighten(c, 0.3), mec=c, mew=0.6,
            zorder=zorder, clip_on=False)
    if not hollow:
        th = offset_copy(ax.transData, fig=ax.figure, x=-ms * 0.16, y=ms * 0.16, units="points")
        ax.plot(x, y, ls="none", marker="o", ms=ms * 0.28, mfc="white", mec="none", alpha=0.55, transform=th,
                zorder=zorder + 1, clip_on=False)


def glossy_handle(m, ms=4.6, hollow=False):
    c, mk = MSTYLE[m]
    return Line2D([], [], ls="none", marker=mk, ms=ms, mfc="white" if hollow else lighten(c, 0.3), mec=c, mew=0.6)


def mws_axes(ax):
    """Full box spines in MWS spine colour, outward ticks on left and bottom, no grid."""
    for s in ax.spines.values():
        s.set_color(SPINE), s.set_linewidth(0.6)
    ax.tick_params(direction="out", colors=SPINE, labelcolor=NAVY, top=False, right=False, pad=1.5)
    ax.xaxis.label.set_color(NAVY), ax.yaxis.label.set_color(NAVY)


def ref_line(ax, x, y, **kw):
    ax.plot(x, y, color=NAVY, lw=0.85, ls=(0, (2.7, 1.4)), zorder=2, **kw)


def on_line(ax, x0, y0, x1, y1, text, frac=0.7, color=NAVY, fs=7, dy=1.5, **kw):
    p, q = ax.transData.transform((x0, y0)), ax.transData.transform((x1, y1))
    ang = np.degrees(np.arctan2(q[1] - p[1], q[0] - p[0]))
    ax.text(x0 + frac * (x1 - x0), y0 + frac * (y1 - y0), text, rotation=ang, rotation_mode="anchor",
            ha="center", va="bottom", fontsize=fs, color=color, fontstyle="italic",
            transform=offset_copy(ax.transData, fig=ax.figure, y=dy, units="points"), **kw)


def tab(fig, x, y0, y1, w, text, ec, fc, tc):
    """MWS group tab: tall rounded box with rotated bold-italic text."""
    bg = fig.axes[0]
    bg.add_patch(FancyBboxPatch((x, y0), w, y1 - y0, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=fc, ec=ec, lw=0.8, transform=fig.transFigure, zorder=0))
    fig.text(x + w / 2, (y0 + y1) / 2, text, rotation=90, ha="center", va="center", fontsize=9,
             fontweight="bold", fontstyle="italic", color=tc)


def background(fig):
    bg = fig.add_axes([0, 0, 1, 1], zorder=-10)
    bg.set_xlim(0, 1), bg.set_ylim(0, 1), bg.axis("off")
    return bg



# --------------------------------------------------------------------------- teaser
# Layout after Motion Without State, Fig. 1 (clips) and Fig. 3 (plot).
def fig_teaser(man):
    per = {m: [r for r in records(m) if r["system"] == "projectile"] for m in models()}
    best = max(per, key=lambda m: (sum(is_valid(r) for r in per[m]), m))
    ok = {(r["scene_seed"], r["noise_seed"], r["theta"]): r for r in per[best] if is_valid(r)}
    gs = (1.6, 9.8, 25)
    seeds = next((s, z) for s in range(4) for z in range(1000, 1004) if all((s, z, g) in ok for g in gs))
    chosen = [ok[(seeds[0], seeds[1], g)] for g in gs]
    _, _, _, t_earth = free_fall(seeds[0], 9.8, [0.0])
    times = np.linspace(0, t_earth, 8)

    # clips: physics (request read literally) and generated, at the same equal times
    rows = []
    xs_all, y_start = [], None
    for r in chosen:
        fr_p, x0, yp, t_floor = free_fall(r["scene_seed"], r["theta"], times)
        fg = frames_rgb(r)
        dt = r.get("dt") or 1.0 / r["fps"]
        idx = np.minimum(np.round(times / dt).astype(int), len(fg) - 1)
        cx = track(r, "blob_cx")
        xs_all += [x0] + list(cx[idx][np.isfinite(cx[idx])])
        y_start = yp[0]
        a, b = fitted_window(r)
        cy = track(r, "blob_cy")
        hit = b < r["n_frames_out"] and np.isfinite(cy[:b]).any()
        rows.append(dict(r=r, fr_p=fr_p, x0=x0, yp=yp, t_floor=t_floor, fg=fg, idx=idx,
                         t_gen=b * dt if hit else None))
    # one crop for all six tiles: every shown ball position, the start and the floor
    xc = 0.5 * (min(xs_all) + max(xs_all))
    ytop, ybot = y_start - 30, R.GROUND_Y + 20
    half_w = max(0.41 * (ybot - ytop), 0.5 * (max(xs_all) - min(xs_all)) + 26)
    crop = (xc - half_w, xc + half_w, ybot, ytop)
    asp = (2 * half_w) / (ybot - ytop)

    H_IN = 3.0
    fig = plt.figure(figsize=(W_IN, H_IN))
    bg = background(fig)
    fy = lambda inch: inch / H_IN
    TABW, L = 0.034, 0.012
    X0 = L + TABW + 0.008
    GAP = 0.004
    TW = 0.155                                      # tile width (figure fraction)
    TH = fy(TW * W_IN / asp)
    TOPS = [fy(2.5), fy(2.5) - TH - fy(0.08)]
    out = dict(model=best, scene_seed=seeds[0], noise_seed=seeds[1], clips=[], window_s=float(t_earth),
               snapshot_times_s=times.round(4).tolist(), crop_px=[round(float(v), 1) for v in crop])
    for i, row in enumerate(rows):
        r, g = row["r"], row["r"]["theta"]
        for k, (img, top) in enumerate(((faded_strobe(row["fr_p"], np.arange(len(times))), TOPS[0]),
                                        (faded_strobe(row["fg"], row["idx"]), TOPS[1]))):
            ax = fig.add_axes([X0 + i * (TW + GAP), top - TH, TW, TH])
            rounded_image(ax, img, crop, r=7)
            ax.plot([crop[0] + 3, crop[1] - 3], [y_start, y_start], color=REL, lw=0.8, ls=(0, (2.4, 1.6)), zorder=3)
            ax.text(0.93, 0.95, f"$g$ = {g:g}", transform=ax.transAxes, ha="right", va="top", fontsize=8,
                    fontweight="bold", fontstyle="italic", color=NAVY, zorder=6)
            tf = row["t_floor"] if k == 0 else row["t_gen"]
            ax.text(0.5, (R.GROUND_Y + 2 + ybot) / 2, f"floor at {tf:.2f} s" if tf is not None else "no floor contact",
                    transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=6.5,
                    fontstyle="italic", color="white", zorder=6)
            if k == 1:                               # the physical path over the same window, dashed
                ax.plot([row["x0"], row["x0"]], [row["yp"][0], row["yp"][-1]], color=NAVY, lw=0.8,
                        ls=(0, (2.2, 1.6)), zorder=3)
                ax.plot([row["x0"]], [row["yp"][-1]], "o", ms=5.2, mfc="none", mec=NAVY, mew=0.8, zorder=3)
                ax.text(0.94, (R.GROUND_Y - 4), f"$\\hat g$ = {num(r['theta_hat'])}",
                        transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7.5, fontweight="bold",
                        fontstyle="italic", color=GEN, zorder=6)
            if i == 0 and k == 0:
                ax.text(crop[1] - 5, y_start + 3, "start\nheight", fontsize=6.2, color="#5d86c0",
                        fontstyle="italic", ha="right", va="top", zorder=6, linespacing=1.0)
        out["clips"].append(dict(clip_id=r["clip_id"], theta=g, theta_hat=r["theta_hat"], r2=r["r2"],
                                 frames_shown=row["idx"].tolist(), floor_time_physics_s=round(row["t_floor"], 4),
                                 floor_time_generated_s=None if row["t_gen"] is None else round(row["t_gen"], 4),
                                 physics_end_y_px=round(float(row["yp"][-1]), 2)))
    tab(fig, L, TOPS[0] - TH, TOPS[0], TABW, "physics", SUB, CARD, NAVY)
    tab(fig, L, TOPS[1] - TH, TOPS[1], TABW, "generated", GEN, GEN_FILL, GEN)
    right = X0 + 3 * TW + 2 * GAP
    letter(fig, L, fy(2.58), "a", f"{label_name(best)}, scene seed {seeds[0]}, noise seed {seeds[1]}")
    fig.text(right, TOPS[1] - TH - fy(0.05), f"snapshots every {times[1]:.2f} s for {t_earth:.2f} s, faint to dark; "
             "dashed: physics over the same time", ha="right", va="top", fontsize=6.3, color=SUB, fontstyle="italic")

    # plot (MWS Fig. 3 a/b)
    ax = fig.add_axes([0.665, fy(0.42), 0.32, fy(2.08)])
    mws_axes(ax)
    grid = sorted({r["theta"] for m in per for r in per[m]})
    ax.axvspan(5, 15, color=BANDC, lw=0, zorder=0)
    ax.text(10, 24.6, "in range", ha="center", va="top", fontsize=6.5, color=SUB, fontstyle="italic")
    ref_line(ax, [0, 26], [0, 26])
    out["medians"] = {}
    order = sorted(per)
    for m in order:
        med = medians(per[m], grid)
        out["medians"][m] = dict(zip(map(str, grid), [None if not np.isfinite(v) else float(v) for v in med]))
        ax.plot(grid, med, color=MSTYLE[m][0], lw=0.75, alpha=0.85, zorder=3)
        glossy(ax, grid, med, m, ms=4.0)
    ax.set_xlim(0, 26), ax.set_ylim(-3, 26)
    ax.set_xticks([0, 5, 10, 15, 20, 25]), ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel("requested $g$ (m s$^{-2}$)", labelpad=1.5)
    ax.set_ylabel("median recovered $\\hat g$", labelpad=1.5)
    on_line(ax, 0, 0, 26, 26, "physics", frac=0.84)
    # the call-out: the range of every other model's medians, leaving out the one model whose medians spread most
    spread = {m: np.ptp([v for v in out["medians"][m].values() if v is not None]) for m in per}
    exc = max(spread, key=lambda m: (spread[m], m))
    others = [v for m in per if m != exc for v in out["medians"][m].values() if v is not None]
    out.update(others_range=[min(others), max(others)], others_n=len(per) - 1, others_excluded=exc,
               others_excluded_spread=float(spread[exc]))
    lo, hi = min(others), max(others)
    xb = 23.4                                         # MWS range bracket with a call-out
    ax.plot([xb - 0.45, xb, xb, xb - 0.45], [lo, lo, hi, hi], color=MAG, lw=0.8, zorder=6)
    ax.text(20.8, 12.2, f"other {WORDS.get(len(per) - 1, len(per) - 1)}:\n{num(lo, 1)} to {num(hi, 1)}", ha="center", va="bottom",
            fontsize=7.2, color=MAG, fontstyle="italic", fontweight="bold", linespacing=1.05)
    ax.annotate("", xy=(xb + 0.15, (lo + hi) / 2 + 0.6), xytext=(22.2, 11.9),
                arrowprops=dict(arrowstyle="-|>", color=MAG, lw=0.7, shrinkA=0, shrinkB=1.5,
                                connectionstyle="arc3,rad=-0.35", mutation_scale=6))
    letter(fig, 0.6, fy(2.58), "b", f"All {WORDS.get(len(order), len(order))} generators, valid clips")
    hs = [glossy_handle(m) for m in order]
    fig.legend(hs, [label_name(m) for m in order], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5,
               fontsize=6.9, handletextpad=0.15, columnspacing=1.0, labelspacing=0.3, borderaxespad=0.2,
               labelcolor=NAVY)
    save(fig, "teaser")
    man["teaser"] = out


# --------------------------------------------------------------------------- pipeline
# Layout after Physics-IQ, Fig. 2.
PIQ = dict(model="#f5ceca", blue="#d8e7fa", yellow="#fff1cc", peach="#ffcc9a", green="#d5e7d4",
           arrow="#9174aa", head="#9a3cf5", gt="#001bc0", gen="#d03400")


def piq_arrow(bg, pts, color=PIQ["arrow"]):
    """Thin elbow arrow through the points (figure fraction), purple filled head (Physics-IQ)."""
    xs, ys = zip(*pts)
    bg.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=0.7, solid_capstyle="butt")
    bg.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color=PIQ["head"], lw=0.7,
                                                                 mutation_scale=6, shrinkA=0, shrinkB=0))


def filmstrip(fig, x, y, w, h, frames, sprocket=0.16):
    """Frames butted together on a black band with white sprocket holes above and below (Physics-IQ)."""
    bg = fig.axes[0]
    sh = h * sprocket
    bg.add_patch(Rectangle((x, y), w, h, fc="black", ec="none", transform=fig.transFigure, zorder=1))
    n = len(frames)
    fw = (w - 0.006) / n
    for k, f in enumerate(frames):
        ax = fig.add_axes([x + 0.003 + k * fw + 0.0015, y + sh, fw - 0.003, h - 2 * sh])
        ax.imshow(f, interpolation="bilinear", aspect="auto")
        off(ax)
    nh = int(round(w / 0.0105))
    for k in range(nh):
        cxh = x + (k + 0.5) * w / nh
        for yy in (y + sh * 0.3, y + h - sh * 0.7):
            bg.add_patch(Rectangle((cxh - 0.0028, yy), 0.0056, sh * 0.4, fc="white", ec="none",
                                   transform=fig.transFigure, zorder=2))


def bracket(bg, spans, y, h, color, up=True):
    """Physics-IQ linking bracket: a square bracket over each span, joined by a line at y + h."""
    s = 1 if up else -1
    mids = []
    for x0, x1 in spans:
        bg.plot([x0, x0, x1, x1], [y, y + s * h * 0.45, y + s * h * 0.45, y], color=color, lw=0.8)
        mids.append((x0 + x1) / 2)
        bg.plot([mids[-1]] * 2, [y + s * h * 0.45, y + s * h], color=color, lw=0.8)
    bg.plot([mids[0], mids[-1]], [y + s * h, y + s * h], color=color, lw=0.8)


def small_plot(fig, rect, x, y, fit=None, ref=None, xlab="", ylab="", pts=True, lw=0.9, color="black"):
    ax = fig.add_axes(rect)
    if ref is not None:
        ax.plot(*ref, color="0.45", lw=0.6, ls=(0, (2.5, 1.5)))
    ax.plot(x, y, "o" if pts else "-", ms=1.6, color=color, mec="none", lw=lw)
    if fit is not None:
        ax.plot(*fit, color=GEN, lw=0.9)
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5), sp.set_color("0.3")
    ax.set_xlabel(xlab, fontsize=5.6, labelpad=0.5), ax.set_ylabel(ylab, fontsize=5.6, labelpad=0.5)
    return ax


def fig_pipeline(man):
    FO = options()
    from physweep.fits import fit_theta, contact_index
    from physweep.validity import object_mask
    H_IN = 2.25
    fig = plt.figure(figsize=(W_IN, H_IN))
    bg = background(fig)
    fx, fy = (lambda i: i / W_IN), (lambda i: i / H_IN)
    r = {(x["scene_seed"], x["noise_seed"], x["theta"]): x for x in records("wan22_i2v_a14b")
         if is_valid(x)}[(0, 1000, 1.6)]
    fg = FO.frames(r)
    dt = r.get("dt") or 1.0 / r["fps"]
    fs_, cxs, cys, g0 = FO.sim("projectile", 1.6, seed=0)
    t_end = (len(fs_) - 1) * R.DT                          # the simulator's last frame
    times = np.linspace(0, t_end, 4)
    grid = sorted({x["theta"] for m in models() for x in records(m) if x["system"] == "projectile"})
    n_models = len(models())
    n_given = sorted({x["n_given"] for m in FRAME_MODELS if FRAME_MODE[m] == "prefix"
                      for x in records(m, FRAME_RUN) if "error" not in x and x.get("n_given")})
    i_sim = np.minimum(np.round(times / R.DT).astype(int), len(fs_) - 1)
    i_gen = np.minimum(np.round(times / dt).astype(int), len(fg) - 1)

    # zone 1: the conditioning deck (first frame in front, given frames behind) and the request
    S1 = fx(0.62)
    for k, j in enumerate((8, 4, 0)):                       # back to front
        x, y = fx(0.06 + 0.075 * k), fy(0.30 + 0.075 * (2 - k))
        ax = fig.add_axes([x, y, S1, fy(0.62)])
        ax.imshow(fs_[j], interpolation="bilinear")
        off(ax)
        for sp in ax.spines.values():
            sp.set_visible(True), sp.set_color("0.55"), sp.set_linewidth(0.4)
    fig.text(fx(0.21 + 0.31), fy(1.10), "First frame", ha="center", va="bottom", fontsize=7.5)
    fig.text(fx(0.43), fy(0.22), "Given frames\n(frame channel)", ha="center", va="top", fontsize=7.2,
             linespacing=1.05)
    fig.text(fx(0.04), fy(2.16), "Request: $g$ = 1.6 m s$^{-2}$", ha="left", va="top", fontsize=7.5)
    fig.text(fx(0.04), fy(1.98), f"one of {len(grid)} values, {grid[0]:g} to {grid[-1]:g}", ha="left", va="top", fontsize=6.3, color="0.3")
    fig.text(fx(0.04), fy(1.57), "text channel: “… 1.6 meters\nper second squared …”",
             ha="left", va="center", fontsize=6.3, fontstyle="italic", color="0.15", linespacing=1.05)

    # zone 2: the generators (pastel box, rotated label)
    MX, MW = fx(1.26), fx(0.2)
    bg.add_patch(Rectangle((MX, fy(0.16)), MW, fy(1.18), fc=PIQ["model"], ec="none", transform=fig.transFigure))
    fig.text(MX + MW / 2, fy(0.75), f"{n_models} frozen video\ngenerators", rotation=90, ha="center", va="center",
             fontsize=6.8, linespacing=1.0, color="#5a2a2a")

    # zone 3: simulated (top) and generated (bottom) filmstrips at the same four times
    SX, SW, SH = fx(1.62), fx(1.86), fy(0.6)
    TOP_Y, GEN_Y = fy(1.27), fy(0.27)
    fig.text(SX + SW / 2, TOP_Y + SH + fy(0.04), f"Simulated frames, 0 to {t_end:.2f} s", ha="center", va="bottom", fontsize=7.5)
    fig.text(SX + SW / 2, GEN_Y + SH + fy(0.04), "Generated frames, same times", ha="center", va="bottom", fontsize=7.5)
    filmstrip(fig, SX, TOP_Y, SW, SH, [fs_[j] for j in i_sim])
    filmstrip(fig, SX, GEN_Y, SW, SH, [fg[j] for j in i_gen])
    xd = fx(1.0)                                           # deck right edge
    piq_arrow(bg, [(xd + fx(0.03), fy(0.62)), (fx(1.14), fy(0.62)), (fx(1.14), TOP_Y + SH / 2),
                   (SX - fx(0.01), TOP_Y + SH / 2)])
    piq_arrow(bg, [(xd + fx(0.03), fy(0.62)), (MX - fx(0.005), fy(0.62))])
    piq_arrow(bg, [(MX + MW + fx(0.005), GEN_Y + SH / 2), (SX - fx(0.01), GEN_Y + SH / 2)])
    bg.plot([fx(1.08), fx(1.14)], [TOP_Y + SH / 2] * 2, color=PIQ["arrow"], lw=0.7)   # request joins the trunk

    # zone 4: four measurement columns (images above and below, pastel boxes between)
    an = json.load(open(os.path.join(REV, "results_v2", "main_text_analysis.json")))["results"]
    n_all, n_ok = sum(v["n_clips"] for v in an.values()), sum(v["n_valid"] for v in an.values())
    ZX, CW, CG = fx(3.72), fx(0.43), fx(0.035)
    IM_T, IM_B, BOX_Y, BOX_H = fy(1.37), fy(0.17), fy(0.72), fy(0.5)
    IMH = fy(0.43)
    fig.text(ZX - fx(0.1), fy(0.97), "Measurements", rotation=90, ha="center", va="center", fontsize=7.5)
    cols = [("Track", "“where the\nball is”", PIQ["blue"]),
            ("Validity", f"{n_ok:,} valid\nof {n_all:,}", PIQ["yellow"]),
            ("Fit", f"$\\hat g$ = {num(r['theta_hat'])}\n(asked 1.6)", PIQ["peach"]),
            ("Sweep", "slope $\\beta$,\n$\\rho$, PRE", PIQ["green"])]
    gray = lambda f: np.asarray(Image.fromarray(np.asarray(f, np.uint8)).convert("L"))
    # simulator and generated tracks, fitted windows
    k_sim = contact_index(cys, g0)
    a, b = FO.window(r)
    cxg, cyg = track(r, "blob_cx"), track(r, "blob_cy")
    g_sim, _ = fit_theta("projectile", cxs[:k_sim], cys[:k_sim], R.DT, ground_row=None)
    sim_hat = []
    for g in grid:
        _, sx, sy, sg = FO.sim("projectile", g, seed=0)
        kk = contact_index(sy, sg)
        sim_hat.append(float(fit_theta("projectile", sx[:kk], sy[:kk], R.DT, ground_row=None)[0]))
    wan_med = medians([x for x in records("wan22_i2v_a14b") if x["system"] == "projectile"], grid)
    for c, (head, body, col) in enumerate(cols):
        x = ZX + c * (CW + CG)
        bg.add_patch(Rectangle((x, BOX_Y), CW, BOX_H, fc=col, ec="none", transform=fig.transFigure))
        fig.text(x + CW / 2, BOX_Y + BOX_H * 0.74, head, ha="center", va="center", fontsize=6.8)
        fig.text(x + CW / 2, BOX_Y + BOX_H * 0.34, body, ha="center", va="center", fontsize=6.0, linespacing=1.05)
        for yb, ylink in ((IM_T, BOX_Y + BOX_H), (IM_B + IMH, BOX_Y)):
            bg.plot([x + CW / 2] * 2, sorted([yb, ylink]), color="black", lw=0.5, zorder=0)
        rt, rb = [x, IM_T, CW, IMH], [x, IM_B, CW, IMH]
        if c == 0:
            for rect, fr, tx, ty, kk in ((rt, fs_, cxs, cys, len(fs_)), (rb, fg, cxg, cyg, b)):
                ax = fig.add_axes(rect)
                ax.imshow(faded_strobe(fr, np.unique(np.linspace(0, min(kk, len(fr)) - 1, 8).round().astype(int))),
                          interpolation="bilinear", aspect="auto")
                ax.plot(tx[:kk], ty[:kk], color=PIQ["gt"] if rect is rt else PIQ["gen"], lw=0.8)
                ax.set_xlim(0, SIZE), ax.set_ylim(SIZE, 0)
                off(ax)
        elif c == 1:
            for rect, fr in ((rt, fs_[i_sim[-1]]), (rb, fg[i_gen[-1]])):
                ax = fig.add_axes(rect)
                gr = gray(fr)
                ax.imshow(object_mask(gr, int(g0)), cmap="gray", interpolation="nearest", aspect="auto")
                off(ax)
        elif c == 2:
            ts, hs = FO.sim_height("projectile", 1.6, 0)
            ts, hs = ts[:k_sim], hs[:k_sim]
            tg, hg = FO.height(r)
            for rect, t_, h_ in ((rt, ts, hs), (rb, tg, hg)):
                co = np.polyfit(t_, h_, 2)
                tt = np.linspace(t_[0], t_[-1], 50)
                small_plot(fig, rect, t_, h_, fit=(tt, np.polyval(co, tt)), xlab="time" if rect is rb else "")
        else:
            for rect, yv in ((rt, sim_hat), (rb, wan_med)):
                ax = small_plot(fig, rect, grid, yv, ref=([0, 26], [0, 26]), xlab="asked $g$" if rect is rb else "",
                                pts=False, lw=0.9, color=PIQ["gt"] if rect is rt else PIQ["gen"])
                ax.plot(grid, yv, "o", ms=1.6, color=PIQ["gt"] if rect is rt else PIQ["gen"], mec="none")
                ax.set_xlim(0, 26), ax.set_ylim(-3, 26)
    # linking brackets: blue = simulator, orange-red = generated (Physics-IQ)
    ZR = ZX + 4 * CW + 3 * CG
    bracket(bg, [(SX + SW * 0.25, SX + SW * 0.75), (ZX, ZR)], TOP_Y + SH + fy(0.17), fy(0.11), PIQ["gt"])
    bracket(bg, [(SX + SW * 0.25, SX + SW * 0.75), (ZX, ZR)], fy(0.12), fy(0.1), PIQ["gen"], up=False)
    man["pipeline"] = dict(model="wan22_i2v_a14b", run="main_text", clip_id=r["clip_id"], theta=1.6,
                           theta_hat=r["theta_hat"], scene_seed=0, noise_seed=1000, times_s=times.tolist(),
                           frames_sim=i_sim.tolist(), frames_gen=i_gen.tolist(), n_clips_text=n_all,
                           n_valid_text=n_ok, sim_theta_hat_scene0=dict(zip(map(str, grid), sim_hat)),
                           sim_theta_hat_g16=float(g_sim),
                           wan_medians=dict(zip(map(str, grid), [None if not np.isfinite(v) else float(v)
                                                                 for v in wan_med])),
                           given_frames_shown=[0, 4, 8], grid=grid, n_models=n_models,
                           n_given_frame_channel=n_given, sim_end_s=round(float(t_end), 4))
    save(fig, "pipeline")


# --------------------------------------------------------------------------- scenes
# Layout after Kang et al. 2025 (How far is video generation from world model), Fig. 2.
KANG_EC = "#afabab"


def strip_v(fig, x, y_top, w, frames, crop=None, ec=KANG_EC):
    """Kang et al. strip: square frames stacked top to bottom, touching, hairline separators, one thin border."""
    bg = fig.axes[0]
    n = len(frames)
    hf = w * fig.get_figwidth() / fig.get_figheight()
    for k, f in enumerate(frames):
        ax = fig.add_axes([x, y_top - (k + 1) * hf, w, hf])
        ax.imshow(f, interpolation="bilinear", extent=(0, SIZE, SIZE, 0))
        if crop is not None:
            ax.set_xlim(crop[0], crop[1]), ax.set_ylim(crop[2], crop[3])
        off(ax)
        if k:
            bg.plot([x, x + w], [y_top - k * hf] * 2, color=ec, lw=0.35, zorder=5)
    bg.add_patch(Rectangle((x, y_top - n * hf), w, n * hf, fc="none", ec=ec, lw=0.45, zorder=5,
                           transform=fig.transFigure))
    return y_top - n * hf


def fig_scenes(man):
    FO = options()
    systems = ("projectile", "bouncing_ball", "inclined_slide")
    thetas = {"projectile": (1.6, 9.8, 25), "bouncing_ball": (0.35, 0.6, 0.9), "inclined_slide": (0.1, 0.4, 1.0)}
    n_sim = len(FO.sim("projectile", 9.8, seed=0)[0])        # the simulator's clip: N_FRAMES at FPS
    t_end = (n_sim - 1) * R.DT
    times = np.linspace(0, t_end, 5)                          # five equal times, first to last frame
    idx = np.round(times / R.DT).astype(int)
    H_IN = 2.62
    fig = plt.figure(figsize=(W_IN, H_IN))
    bg = background(fig)
    fx, fy = (lambda i: i / W_IN), (lambda i: i / H_IN)
    LEFT, GG, SG = fx(0.3), fx(0.13), fx(0.035)
    SW = (1 - LEFT - fx(0.05) - 2 * GG - 9 * SG) / 12
    TOP = fy(2.3)
    out = dict(scene_seed=0, thetas=thetas, frame_rate=R.FPS, n_frames=n_sim, times_s=times.round(4).tolist(),
               frames_shown=idx.tolist(), shaded_theta={}, crops={}, crop_zoom={})
    x = LEFT
    for i, sname in enumerate(systems):
        x_group = x
        crop = None
        if sname == "bouncing_ball":                      # small drop: frames cropped near the floor
            _, cx, cy, g0 = FO.sim(sname, thetas[sname][1], seed=0)
            crop = (cx[0] - 32, cx[0] + 32, g0 + 8, g0 - 56)
            out["crops"][sname] = [round(float(v), 1) for v in crop]
            out["crop_zoom"][sname] = SIZE / (crop[1] - crop[0])
        cols = [(th, "structured") for th in thetas[sname]] + [(thetas[sname][1], "shaded")]
        for j, (th, style) in enumerate(cols):
            if style == "structured":
                fr, *_ = FO.sim(sname, th, seed=0)
            else:
                fr = np.repeat(render_ground_truth(sname, th, 0, "shaded")[..., None], 3, axis=3)
            assert len(fr) == n_sim
            bot = strip_v(fig, x, TOP, SW, [fr[k] for k in idx], crop=crop)
            lab = f"${SYM[sname]}$ = {th:g}"
            fig.text(x + SW / 2, bot - fy(0.045), lab, ha="center", va="top", fontsize=6.8)
            if style == "shaded":
                fig.text(x + SW / 2, bot - fy(0.165), "shaded", ha="center", va="top", fontsize=6.3,
                         fontstyle="italic", color="0.35")
                out["shaded_theta"][sname] = th
            x += SW + (SG if j < 3 else 0)
        zoom = f" (near the floor, {SIZE / (crop[1] - crop[0]):g}$\\times$)" if crop is not None else ""
        name = SYSTEM_NAMES[sname] + zoom
        fig.text((x_group + x) / 2, TOP + fy(0.07), name, ha="center", va="bottom", fontsize=8.2)
        x += GG
    # one long time arrow down the left (Kang et al.)
    bg.annotate("", xy=(fx(0.21), bot), xytext=(fx(0.21), TOP), arrowprops=dict(arrowstyle="-|>", color="black",
                                                                              lw=0.6, mutation_scale=7))
    fig.text(fx(0.21), TOP + fy(0.03), "0 s", ha="center", va="bottom", fontsize=6.3)
    fig.text(fx(0.21), bot - fy(0.03), f"{t_end:.2f} s", ha="center", va="top", fontsize=6.3)
    save(fig, "scenes")
    man["scenes"] = out


# --------------------------------------------------------------------------- trackers
# Layout after PhysResponse, Fig. 6.
PR = dict(navy="#1c2231", gold="#b8860b", frame="#212330", band="#edf0f5", purple="#8e2ca4")


def halo(color="white", w=1.6):
    import matplotlib.patheffects as pe
    return [pe.withStroke(linewidth=w, foreground=color)]


def fig_trackers(man, n_show=5):
    from physweep.fits import contact_index
    rows, n_valid = [], 0
    for m in models():
        for r in records(m):
            n_valid += is_valid(r)
            if is_valid(r) and r.get("second_tracker") == "disagree" and r.get("cot_theta_hat") is not None:
                a, b = r["theta_hat"], r["cot_theta_hat"]
                rows.append((abs(a - b) / max(1e-9, (abs(a) + abs(b)) / 2), dict(r, model=m)))
    rows = [r for _, r in sorted(rows, key=lambda t: (-t[0], t[1]["clip_id"]))]
    n_all = len(rows)
    rows = rows[:n_show]
    n = len(rows)
    H_IN = 3.05
    fig = plt.figure(figsize=(W_IN, H_IN))
    bg = background(fig)
    fx, fy = (lambda i: i / W_IN), (lambda i: i / H_IN)
    L, GAP = fx(0.04), fx(0.1)
    W = (1 - L - fx(0.36) - (n - 1) * GAP) / n
    HI = W * W_IN / H_IN
    IMTOP = fy(2.8)
    cols = (("blob", PR["navy"], 1.5, "blob"), ("cot", PR["gold"], 1.1, "CoTr."))
    out = dict(n_disagree=n_all, n_valid=n_valid, shown=[])
    for j, r in enumerate(rows):
        fr = frames_rgb(r)
        nf = len(fr)
        dt = r.get("dt") or 1.0 / r["fps"]
        ends = {}
        for key, *_ in cols:
            cy = track(r, f"{key}_cy")
            ends[key] = contact_index(cy, r["ground_row0"]) if r["system"] in ("projectile", "inclined_slide") else nf
        idx = np.unique(np.linspace(0, max(ends.values()) - 1, 8).round().astype(int))
        x = L + j * (W + GAP)
        ax = fig.add_axes([x, IMTOP - HI, W, HI])
        if r["model"] in NO_FRAMES:
            # none of its generated frames: the tracks go on our own input (conditioning) frame
            f0 = render_ground_truth(r["system"], r["theta"], r["scene_seed"], r.get("style", "structured"))[0]
            ax.imshow(np.repeat(f0[..., None], 3, axis=2) if f0.ndim == 2 else f0, extent=(0, SIZE, SIZE, 0),
                      interpolation="bilinear")
            ax.text(0.95, 0.3, "input frame", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2,
                    color=SUB, path_effects=halo())
        else:
            ax.imshow(faded_strobe(fr, idx), extent=(0, SIZE, SIZE, 0), interpolation="bilinear")
        off(ax)
        for sp in ax.spines.values():
            sp.set_visible(True), sp.set_color(PR["frame"]), sp.set_linewidth(0.8)
        for key, col, lw, name in cols:
            tx, ty = track(r, f"{key}_cx")[:ends[key]], track(r, f"{key}_cy")[:ends[key]]
            ax.plot(tx, ty, color=col, lw=lw, solid_capstyle="round", path_effects=halo("white", lw + 1.2))
            k = np.where(np.isfinite(tx))[0]
            if len(k):
                ax.plot(tx[k[-1]], ty[k[-1]], "o", ms=3.2, mfc=col, mec="white", mew=0.6, zorder=6)
        ax.set_xlim(0, SIZE), ax.set_ylim(SIZE, 0)
        ax.text(0.95, 0.95, f"${SYM[r['system']]}$ = {r['theta']:g}", transform=ax.transAxes, ha="right", va="top",
                fontsize=6.6, color=PR["purple"], path_effects=halo())
        for (key, col, lw, name), yy in zip(cols, (0.81, 0.68)):
            val = r["theta_hat"] if key == "blob" else r["cot_theta_hat"]
            ax.text(0.95, yy, f"$\\hat{{{SYM[r['system']]}}}$ = {num(val)}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=6.6, color=col, fontweight="bold", path_effects=halo())
        fig.text(x + W / 2, IMTOP - HI - fy(0.04), f"{label_name(r['model'])}\n{SYSTEM_NAMES[r['system']]}",
                 ha="center", va="top", fontsize=6.8, linespacing=1.1, color="black")
        # (b) the fitted coordinate over time
        ax = fig.add_axes([x + fx(0.21), fy(0.32), W - fx(0.21), fy(0.86)])
        for key, col, lw, name in cols:
            u = fit_coordinate(r["system"], track(r, f"{key}_cx"), track(r, f"{key}_cy"), r["ground_row0"])
            t = np.arange(nf) * dt
            ax.plot(t, u, color=col, lw=lw * 0.75)
            if ends[key] < nf:
                ax.axvline((ends[key] - 0.5) * dt, color=col, lw=0.6, ls=(0, (1, 1.2)))
            if j == n - 1:
                kk = np.where(np.isfinite(u))[0][-1]
                ax.text(t[-1] * 1.06, u[kk] + (4 if key == "blob" else -4), name, color=col, fontsize=6.8,
                        fontweight="bold", ha="left", va="bottom" if key == "blob" else "top", clip_on=False)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(direction="out", labelsize=6, pad=1.2, length=2)
        ax.set_xlabel("time (s)", fontsize=6.8, labelpad=0.8)
        ax.set_ylabel(COORD_LABEL[r["system"]], fontsize=6.4, labelpad=0.8)
        out["shown"].append(dict(clip_id=r["clip_id"], model=r["model"], system=r["system"], theta=r["theta"],
                                 theta_hat_blob=r["theta_hat"], theta_hat_cotracker=r["cot_theta_hat"],
                                 fit_end_frame_blob=int(ends["blob"]), fit_end_frame_cotracker=int(ends["cot"]),
                                 n_frames=int(nf), background="input_frame" if r["model"] in NO_FRAMES else "strobe",
                                 **same_window_estimates(r, ends, dt)))
    fig.text(fx(0.02), IMTOP + fy(0.06), "(a)", fontsize=8, fontweight="bold", va="bottom")
    fig.text(fx(0.27), IMTOP + fy(0.06), "Both tracks over the fitted frames; asked value (purple) and each estimate",
             fontsize=7.5, va="bottom")
    x_lab = L + (n - 1) * (W + GAP) + W + fx(0.05)
    fig.text(x_lab, IMTOP - HI * 0.42, "blob\ntrack", color=PR["navy"], fontsize=6.8, fontweight="bold",
             va="center", linespacing=1.05)
    fig.text(x_lab, IMTOP - HI * 0.62, "CoTr.", color=PR["gold"], fontsize=6.8, fontweight="bold", va="center")
    fig.text(fx(0.02), fy(1.33), "(b)", fontsize=8, fontweight="bold", va="bottom")
    fig.text(fx(0.27), fy(1.33), "The fitted coordinate over time; dotted: floor contact found by each tracker",
             fontsize=7.5, va="bottom")
    save(fig, "trackers")
    man["trackers"] = out


# --------------------------------------------------------------------------- failures
# Layout after PhysResponse, Fig. 7.
F7 = dict(card="#ECEAED", ref="#DAE8F3", gen="#F3D0D6", red="#C00000", cell="#F6E4D8", cell_ec="#2b3550",
          panel="#E6EEF8", panel_ec="#6F8FC0", group="#305088", purple="#6B30A0")


FAIL_NAME = {"multiple_objects": "Extra objects", "unstable_size": "Ball grows", "camera": "Camera moves",
             "static": "No motion", "fit": "Bad fit"}


def gray_frames(r):
    """The clip as the validity checks saw it: centre square crop, to grey ("L"), bilinear to 256
    (physweep.generators.to_analysis_frames, repeated here so the GPU stack is not imported)."""
    import imageio.v2 as iio
    from PIL import Image
    out = []
    for f in iio.get_reader(os.path.join(OUT_ROOT, RUN, r["model"], r["video"])):
        f = np.asarray(f)[..., :3]
        h, w = f.shape[:2]
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        crop = Image.fromarray(f[y0:y0 + side, x0:x0 + side]).convert("L")
        out.append(np.asarray(crop.resize((SIZE, SIZE), Image.BILINEAR)))
    return np.stack(out)


def detections(gray, ground_row, a0):
    """Bounding boxes of the components the shape check counts (validity.shape_stats' rule)."""
    from scipy import ndimage
    from physweep import validity as V
    m = V.object_mask(gray, ground_row)
    lab, n = ndimage.label(m)
    min_area = max(V.MIN_AREA_ABS, V.MIN_AREA_FRAC * a0)
    boxes = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is not None and (lab[sl] == k).sum() >= min_area:
            boxes.append((sl[1].start, sl[0].start, sl[1].stop, sl[0].stop))
    return boxes


def fig_failures(man):
    from physweep import validity as V
    from physweep.conditioning import render_ground_truth
    from physweep.fits import fit_theta
    sel = pick_failures()
    kinds = [k for k in ("multiple_objects", "unstable_size", "camera", "static", "fit") if sel.get(k)]
    NT = 6
    FW, GAPC, HEAD = 0.4, 0.08, 0.4
    H_IN = HEAD + len(kinds) * (2 * FW + GAPC) + 0.04
    fig = plt.figure(figsize=(W_IN, H_IN))
    bg = background(fig)
    bg.set_xlim(0, W_IN), bg.set_ylim(0, H_IN)
    Y = lambda v: H_IN - v
    XG, XC, CW, XP, PW, XF = 0.04, 0.25, 0.76, 1.04, 0.46, 1.54
    XD0 = XF + NT * FW + 0.08
    XD1 = W_IN - 0.03
    for x, t in ((XC + CW / 2, "Condition"), (XF + NT * FW / 2, "Time-aligned evidence"), ((XD0 + XD1) / 2, "Diagnostics")):
        bg.text(x, Y(0.02), t, ha="center", va="top", fontsize=9.5, fontweight="bold")
    for j in range(NT):
        lab = "0" if j == 0 else ("$T$" if j == NT - 1 else f"{j / (NT - 1):.1f}$T$")
        bg.text(XF + (j + 0.5) * FW, Y(HEAD - 0.045), f"$t$ = {lab}", ha="center", va="bottom", fontsize=6.6)
    # diagnostics panel
    top0 = HEAD
    bg.add_patch(FancyBboxPatch((XD0, Y(H_IN - 0.02)), XD1 - XD0, H_IN - 0.02 - top0 + 0.2,
                                boxstyle="round,pad=0,rounding_size=0.07", fc=F7["panel"], ec=F7["panel_ec"], lw=0.8))
    XM = (XD0 + XD1) / 2
    bg.text((XD0 + XM) / 2 + 0.02, Y(top0 - 0.1), "Evidence", ha="center", va="center", fontsize=7, fontweight="bold")
    bg.text((XM + XD1) / 2, Y(top0 - 0.1), "Finding", ha="center", va="center", fontsize=7, fontweight="bold")
    out = {}
    for i, k in enumerate(kinds):
        r = sel[k]
        top = HEAD + i * (2 * FW + GAPC)
        fps = r["fps"]
        dt = r.get("dt") or 1.0 / fps
        gray = gray_frames(r)
        rgb = frames_rgb(r)
        n = len(gray)
        T = (n - 1) * dt
        times = np.linspace(0, T, NT)
        gi = np.minimum(np.round(times / dt).astype(int), n - 1)
        st_g = V.shape_stats(gray)
        if r["system"] == "projectile":
            # the request read literally, as in the teaser: the first frame's ball dropped from rest under g,
            # at the generated clip's own frame times (simulate_projectile's arc depends on the clip length)
            ref = free_fall(r["scene_seed"], r["theta"], np.arange(n) * dt)[0][..., 0]
            ref_kind, ref_dt, ri = "free_fall", dt, gi
        else:
            nref = int(round(T / R.DT)) + 1
            ref = render_ground_truth(r["system"], r["theta"], r["scene_seed"], "structured", n_frames=nref)
            ref_kind, ref_dt = "render_ground_truth", R.DT
            ri = np.minimum(np.round(times / R.DT).astype(int), nref - 1)
        nref = len(ref)
        st_r = V.shape_stats(ref)
        rcx, rcy = V.centroid_track_above(ref, st_r["ground_row0"])
        ref_hat, ref_r2 = fit_theta(r["system"], rcx, rcy, ref_dt, ground_row=st_r["ground_row0"])
        g_rows = V.ground_rows(gray)
        a0_g = max(float(V.object_mask(gray[0], st_g["ground_row0"]).sum()), 1.0)
        a0_r = max(float(V.object_mask(ref[0], st_r["ground_row0"]).sum()), 1.0)
        for row, (frames, idx, a0, g0, name) in enumerate(((ref, ri, a0_r, st_r["ground_row0"], "Reference"),
                                                          (rgb, gi, a0_g, st_g["ground_row0"], "Generated"))):
            ytop = top + row * FW
            for j, t in enumerate(idx):
                ax = fig.add_axes([(XF + j * FW) / W_IN, Y(ytop + FW) / H_IN, FW / W_IN, FW / H_IN])
                im = frames[t] if frames.ndim == 4 else np.repeat(frames[t][..., None], 3, axis=2)
                ax.imshow(im, extent=(0, SIZE, SIZE, 0), interpolation="bilinear")
                off(ax)
                src = ref[t] if row == 0 else gray[t]
                for (x0, y0, x1, y1) in detections(src, g0, a0):
                    ax.add_patch(Rectangle((x0 - 3, y0 - 3), x1 - x0 + 6, y1 - y0 + 6, fill=False, ec=F7["red"], lw=0.7))
                if row == 1 and k == "camera" and abs(int(g_rows[t]) - int(g_rows[0])) > V.CAMERA_MAX_SHIFT_PX:
                    ax.axhline(g_rows[t], color=F7["red"], lw=0.6, ls=(0, (2, 1.2)))
                    ax.axhline(g_rows[0], color=F7["red"], lw=0.4, alpha=0.5)
                ax.set_xlim(0, SIZE), ax.set_ylim(SIZE, 0)
            # row pill
            bg.add_patch(FancyBboxPatch((XP, Y(ytop + FW - 0.03)), PW, FW - 0.06, boxstyle="round,pad=0,rounding_size=0.05",
                                        fc=F7["ref"] if row == 0 else F7["gen"], ec="none"))
            bg.text(XP + PW / 2, Y(ytop + FW / 2), name, ha="center", va="center", fontsize=7, fontweight="bold")
        bg.add_patch(Rectangle((XF, Y(top + 2 * FW)), NT * FW, 2 * FW, fill=False, ec="#afabab", lw=0.4))
        # condition card
        bg.add_patch(FancyBboxPatch((XC, Y(top + 2 * FW - 0.02)), CW, 2 * FW - 0.04, boxstyle="round,pad=0,rounding_size=0.07",
                                    fc=F7["card"], ec="none"))
        cxm = XC + CW / 2
        bg.text(cxm, Y(top + 0.14), FAIL_NAME[k], ha="center", va="center", fontsize=8, fontweight="bold")
        bg.text(cxm, Y(top + 0.32), f"${SYM[r['system']]}$ = {r['theta']:g}", ha="center", va="center",
                fontsize=7.2, color=F7["purple"])
        bg.text(cxm, Y(top + 0.47), label_name(r["model"]), ha="center", va="center", fontsize=6.2,
                color=MSTYLE[r["model"]][0], fontweight="bold")
        bg.text(cxm, Y(top + 0.6), SYSTEM_NAMES[r["system"]], ha="center", va="center", fontsize=6.4)
        bg.text(cxm, Y(top + 0.71), f"$T$ = {T:.2f} s", ha="center", va="center", fontsize=6.2, color=SUB)
        # diagnostics cell: evidence | finding
        lim = {"multiple_objects": f"pass: one in {V.SINGLE_OBJECT_FRAC:.0%}",
               "unstable_size": f"pass: {V.SIZE_RANGE[0]:g}$\\times$ to {V.SIZE_RANGE[1]:g}$\\times$",
               "camera": f"pass: $\\leq$ {V.CAMERA_MAX_SHIFT_PX} px",
               "static": f"static: < {V.DISK_RADIUS} px",
               "fit": f"pass: $R^2 \\geq$ {V.FIT_R2_GATE:g}"}[k]
        qty = {"multiple_objects": "objects per frame", "unstable_size": "area / first frame",
               "camera": "floor-line shift", "static": "largest ball move", "fit": "fit $R^2$"}[k]
        ev = {"multiple_objects": (f"Ref: {st_r['max_components']}", f"Gen: up to {r['max_components']}"),
              "unstable_size": (f"Ref: $\\leq$ {st_r['max_area_ratio']:.1f}$\\times$", f"Gen: {r['max_area_ratio']:.1f}$\\times$"),
              "camera": (f"Ref: {st_r['ground_row_shift']} px", f"Gen: {r['ground_row_shift']} px"),
              "static": (f"Ref: {st_r['max_displacement_px']:.0f} px", f"Gen: {r['max_displacement_px']:.1f} px"),
              "fit": (f"Ref: {num(ref_r2)}", f"Gen: {num(r['r2'])}")}[k]
        code, short = FAIL_SHOW[k]
        ytc, ybc = top + 0.04, top + 2 * FW - 0.04
        bg.add_patch(Rectangle((XD0 + 0.05, Y(ybc)), XD1 - XD0 - 0.1, ybc - ytc, fc=F7["cell"], ec=F7["cell_ec"], lw=0.6))
        bg.plot([XM, XM], [Y(ytc + 0.03), Y(ybc - 0.03)], color=F7["cell_ec"], lw=0.5, ls=(0, (1, 1.5)))
        ymid = (ytc + ybc) / 2
        xe = (XD0 + 0.05 + XM) / 2
        bg.text(xe, Y(ymid - 0.2), qty, ha="center", va="center", fontsize=6, fontstyle="italic")
        bg.text(xe, Y(ymid - 0.07), ev[0], ha="center", va="center", fontsize=6.3)
        bg.text(xe, Y(ymid + 0.06), ev[1], ha="center", va="center", fontsize=6.3, fontweight="bold")
        bg.text(xe, Y(ymid + 0.2), lim, ha="center", va="center", fontsize=5.7, color=SUB, fontstyle="italic")
        xf = (XM + XD1 - 0.05) / 2
        bg.text(xf, Y(ymid - 0.09), code, ha="center", va="center", fontsize=6.3, fontweight="bold", color=F7["red"])
        bg.text(xf, Y(ymid + 0.08), short.replace("does not", "does\nnot"), ha="center", va="center", fontsize=6.5,
                fontweight="bold", linespacing=1.05)
        out[k] = dict(clip_id=r["clip_id"], model=r["model"], system=r["system"], theta=r["theta"],
                      scene_seed=r["scene_seed"], label=r["label"], rule=SELECTION[k], shown=describe(k, r),
                      clip_length_s=round(float(T), 4), times_s=[round(float(t), 4) for t in times],
                      frames_shown_generated=gi.tolist(), frames_shown_reference=ri.tolist(),
                      reference=dict(source=ref_kind, dt_s=round(float(ref_dt), 5), n_frames=nref, max_components=st_r["max_components"],
                                     max_area_ratio=round(st_r["max_area_ratio"], 3),
                                     ground_row_shift=st_r["ground_row_shift"],
                                     max_displacement_px=round(st_r["max_displacement_px"], 2),
                                     theta_hat=None if not np.isfinite(ref_hat) else round(float(ref_hat), 4),
                                     r2=round(float(ref_r2), 4)),
                      generated_recomputed_from_video=dict(max_components=st_g["max_components"],
                                                           max_area_ratio=round(st_g["max_area_ratio"], 3),
                                                           ground_row_shift=st_g["ground_row_shift"],
                                                           max_displacement_px=round(st_g["max_displacement_px"], 2)))
    # dotted group border around the two shape failures (PhysResponse's "speed pair")
    grp = [i for i, k in enumerate(kinds) if k in ("multiple_objects", "unstable_size")]
    if len(grp) == 2 and grp[1] == grp[0] + 1:
        t0 = HEAD + grp[0] * (2 * FW + GAPC) - 0.03
        t1 = HEAD + (grp[1] + 1) * (2 * FW + GAPC) - GAPC + 0.03
        bg.add_patch(Rectangle((XG, Y(t1)), XD0 - 0.03 - XG, t1 - t0, fill=False, ec=F7["group"], lw=1.1, ls=(0, (1, 1.2))))
        bg.text(XG + 0.11, Y((t0 + t1) / 2), "shape check", rotation=90, ha="center", va="center", fontsize=8,
                fontweight="bold")
    save(fig, "failures")
    man["failures"] = out


# --------------------------------------------------------------------------- photo
# Layout after Objects in generated videos are slower than they appear, Figs. 15/3 (tiles) and 2 (plot).
def strobe_ends(fr, idx, thr=40, mid_alpha=0.35):
    """Strobe as in "Objects in generated videos are slower...": background = median of the chosen frames; the
    middle positions pasted faint, the first and the last opaque (pasted last, so they sit on top)."""
    st = fr[idx].astype(float)
    bgm = np.median(st, axis=0)
    out = bgm.copy()
    order = list(range(1, len(st) - 1)) + [0, len(st) - 1]
    for k in order:
        m = np.abs(st[k] - bgm).max(axis=-1) > thr
        al = 1.0 if k in (0, len(st) - 1) else mid_alpha
        out[m] = (1 - al) * out[m] + al * st[k][m]
    return out.clip(0, 255).astype(np.uint8)


def texture_name(aid):
    import re
    from physweep import photo
    name = json.load(open(photo.MANIFEST))[aid]["name"]
    return re.sub(r"\s*\d+", "", name).lower()


def fig_photo(man):
    from physweep import photo, render as Rr
    from physweep.conditioning import PROJECTILE_CLEARANCE_PX
    H_IN = 2.95
    fig = plt.figure(figsize=(W_IN, H_IN))
    bg = background(fig)
    fx, fy = (lambda i: i / W_IN), (lambda i: i / H_IN)
    X0, WB, G = 0.05, 3.3, 0.025
    rooms = photo.load_cfg()["rooms"]
    out = dict(rooms=rooms)
    TW = (WB - 3 * G) / 4
    TOP = 2.72
    for s_ in range(4):                                   # (a) the four rooms, conditioning frame, g = 9.8
        master = Rr.simulate_projectile(g=9.8, seed=s_, ground_clearance_px=PROJECTILE_CLEARANCE_PX, style="photo")[0]
        ax = fig.add_axes([fx(X0 + s_ * (TW + G)), fy(TOP - TW), fx(TW), fy(TW)])
        ax.imshow(photo.analysis_square(master[:1])[0], extent=(0, SIZE, SIZE, 0), interpolation="bilinear")
        off(ax)
        fig.text(fx(X0 + s_ * (TW + G) + TW / 2), fy(TOP - TW - 0.04), f"Room {s_}", ha="center", va="top", fontsize=7.5)
        fig.text(fx(X0 + s_ * (TW + G) + TW / 2), fy(TOP - TW - 0.165),
                 f"{texture_name(rooms[s_]['wall'])}\n{texture_name(rooms[s_]['floor'])}", ha="center", va="top",
                 fontsize=5.8, color=SUB, linespacing=1.1)
    fig.text(fx(X0), fy(TOP + 0.04), "(a)", fontsize=8, fontweight="bold", va="bottom")
    fig.text(fx(X0 + 0.25), fy(TOP + 0.04), "First frame of each room, as the analysis sees it", fontsize=7.5, va="bottom")

    m, run = "wan22_i2v_a14b", "photo_text"
    ok = {(r["scene_seed"], r["noise_seed"], r["theta"]): r for r in records(m, run)
          if r["system"] == "projectile" and is_valid(r)}
    gs = (1.6, 9.8, 25)
    seeds = next((s_, z) for s_ in range(4) for z in range(1000, 1004) if all((s_, z, g) in ok for g in gs))
    out.update(model=m, run=run, scene_seed=seeds[0], noise_seed=seeds[1], clips=[])
    CW = (WB - 2 * G) / 3
    TOP2 = TOP - TW - 0.6
    for i, g in enumerate(gs):                            # (b) three valid clips, same seeds, strobe
        r = ok[(seeds[0], seeds[1], g)]
        fr = frames_rgb(r, run=run)
        a, b = fitted_window(r)
        idx = np.unique(np.linspace(a, b - 1, 8).round().astype(int))
        x = X0 + i * (CW + G)
        h = min(CW, TOP2 - 0.33)
        ax = fig.add_axes([fx(x), fy(TOP2 - h), fx(CW), fy(h)])
        crop = (0, SIZE, SIZE * (0.5 + 0.5 * h / CW), SIZE * (0.5 - 0.5 * h / CW))
        ax.imshow(strobe_ends(fr, idx), extent=(0, SIZE, SIZE, 0), interpolation="bilinear")
        ax.set_xlim(0, SIZE), ax.set_ylim(SIZE, SIZE - SIZE * h / CW)
        off(ax)
        fig.text(fx(x + CW / 2), fy(TOP2 - h - 0.04), f"$g$ = {g:g},  $\\hat g$ = {num(r['theta_hat'])}",
                 ha="center", va="top", fontsize=7.5)
        out["clips"].append(dict(clip_id=r["clip_id"], theta=g, theta_hat=r["theta_hat"], frames_shown=idx.tolist(),
                                 rows_shown=[int(SIZE - SIZE * h / CW), SIZE]))
    fig.text(fx(X0), fy(TOP2 + 0.04), "(b)", fontsize=8, fontweight="bold", va="bottom")
    fig.text(fx(X0 + 0.25), fy(TOP2 + 0.04), f"{label_name(m)}, text channel, room {seeds[0]}: first and last "
             "positions solid", fontsize=7.5, va="bottom")

    # (c) median g_hat vs g, Fig. 2 style: light grid, full box, thick lines, thick dashed physics, legend box
    ax = fig.add_axes([fx(3.85), fy(0.36), fx(1.68), fy(2.38)])
    grid = [1.6, 5, 7, 9.8, 12, 15, 25]
    ax.grid(True, color="#e6e6e6", lw=0.5, zorder=0)
    for sp in ax.spines.values():
        sp.set_color("#333333"), sp.set_linewidth(0.6)
    ax.plot([0, 26], [0, 26], color="#444444", ls=(0, (4, 2)), lw=1.6, zorder=2)
    series = [("dynamicrafter", "photo_text"), ("wan22_i2v_a14b", "photo_text"), ("ltx2", "photo_text"),
              ("cosmos2_2b", "photo_text"), ("ltx2", "photo_frame")]
    out["medians"], allv = {}, []
    for mm, rr in series:
        rs = [r for r in records(mm, rr) if r["system"] == "projectile" and is_valid(r)]
        med = medians(rs, grid)
        out["medians"][f"{rr}/{mm}"] = [None if not np.isfinite(x) else float(x) for x in med]
        allv += [x for x in med if np.isfinite(x)]
        col = MSTYLE[mm][0]
        mk = dict(marker=MSTYLE[mm][1], ms=3.2, mec=col, mew=0.6)
        if rr == "photo_frame":
            kw, lab = dict(ls=(0, (5, 1.5, 1, 1.5)), lw=1.5, mfc="white"), f"{label_name(mm)}, frame ch."
        elif mm == "cosmos2_2b":
            kw, lab = dict(ls=(0, (1, 1.2)), lw=1.5, mfc=col), f"{label_name(mm)}*"
        else:
            kw, lab = dict(lw=1.5, mfc=col), label_name(mm)
        ax.plot(grid, med, color=col, zorder=3, label=lab, solid_capstyle="round", **mk, **kw)
    ytop = max(31, max(allv) + 12)
    ax.set_xlim(0, 26), ax.set_ylim(min(-4, min(allv) - 1), ytop)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    on_line(ax, 0, 0, 26, 26, "physics, $\\hat g = g$", 0.8, color="#333333", fs=6.8, dy=1.2)
    ax.tick_params(labelsize=6.5, length=2, pad=1.5)
    ax.set_xlabel("asked $g$ (m s$^{-2}$)", fontsize=7.5, labelpad=1.2)
    ax.set_ylabel("median recovered $\\hat g$ (m s$^{-2}$)", fontsize=7.5, labelpad=1.2)
    leg = ax.legend(loc="upper left", fontsize=5.8, frameon=True, fancybox=True, framealpha=0.92, edgecolor="#cccccc",
                    handlelength=2.2, handletextpad=0.4, borderpad=0.4, labelspacing=0.3)
    leg.get_frame().set_linewidth(0.5)
    fig.text(fx(3.85 - 0.33), fy(TOP + 0.04), "(c)", fontsize=8, fontweight="bold", va="bottom")
    fig.text(fx(3.85 - 0.08), fy(TOP + 0.04), "Photo scenes, valid clips", fontsize=7.5, va="bottom")
    fig.text(fx(3.85 + 1.68), fy(0.02), "text channel unless marked; * fewer than 25% of clips valid", ha="right",
             va="bottom", fontsize=5.6, color=SUB, fontstyle="italic")
    save(fig, "photo")
    man["photo"] = out


# --------------------------------------------------------------------------- frame
# Layout after Kang et al. 2025, Fig. 10 (clips) and Motion Without State, Fig. 3 (plots).
GIVEN_SHADE = ("#6f6f6f", 0.38)          # Kang shades the given frame; darker here so it reads on light grey


def fig_frame(man):
    from physweep_metrics import faithfulness_slope
    from v2_frame_analysis import pair_references
    from physweep.conditioning import prefix_clip_frames
    from physweep.validity import centroid_track_above, shape_stats
    FRUN, FMODELS, FMODE = FRAME_RUN, FRAME_MODELS, FRAME_MODE
    per = {m: [r for r in records(m, FRUN) if r["system"] == "projectile" and "error" not in r] for m in FMODELS}
    txt = {m: [r for r in records(m) if r["system"] == "projectile"] for m in FMODELS}

    def beta(rs):
        v = [r for r in rs if is_valid(r) and r["split"] == "in"]
        return faithfulness_slope([r["theta"] for r in v], [r["theta_hat"] for r in v]) if len(v) >= 3 else -np.inf

    best = max(FMODELS, key=lambda m: beta(per[m]))
    ok = {(r["scene_seed"], r["noise_seed"], r["theta"]): r for r in per[best] if is_valid(r)}
    gs = (1.6, 9.8, 25)
    seeds = next((s_, z) for s_ in range(4) for z in range(1000, 1004) if all((s_, z, g) in ok for g in gs))
    out = dict(model=best, beta_in=float(beta(per[best])), scene_seed=seeds[0], noise_seed=seeds[1], clips=[])

    H_IN = 3.55
    fig = plt.figure(figsize=(W_IN, H_IN))
    bg = background(fig)
    fx, fy = (lambda i: i / W_IN), (lambda i: i / H_IN)
    NC, LEFT, BG_ = 5, 0.5, 0.1
    FWd = (W_IN - LEFT - 0.03 - 2 * BG_) / (3 * NC)
    TOPA = 3.27
    for i, g in enumerate(gs):
        r = ok[(seeds[0], seeds[1], g)]
        fps, dt, k_given = r["fps"], r["dt"], r["n_given"]
        nsim = prefix_clip_frames(k_given, fps) if FMODE[best] == "prefix" else R.N_FRAMES
        sim = render_ground_truth("projectile", g, seeds[0], "structured", n_frames=nsim,
                                  dt_scale=R.FPS / float(fps) if FMODE[best] == "prefix" else 1.0)
        sdt = (1.0 / fps) if FMODE[best] == "prefix" else R.DT
        times = np.linspace(0, (nsim - 1) * sdt, NC)
        si = np.minimum(np.round(times / sdt).astype(int), nsim - 1)
        gi = np.minimum(np.round(times / dt).astype(int), r["n_frames_out"] - 1)
        scx, scy = centroid_track_above(sim, shape_stats(sim)["ground_row0"])
        cx, cy = track(r, "blob_cx"), track(r, "blob_cy")
        if best in NO_FRAMES:
            # none of its generated frames: our renderer draws the ball at the position tracked in the clip
            seen = np.isfinite(cx[gi]) & np.isfinite(cy[gi])
            pos = np.c_[np.where(seen, cx[gi], -1e3), np.where(seen, cy[gi], -1e3)]
            gen, gen_idx = R._render_positions(pos, "structured", R._scene_with_shadow("structured"), seed=seeds[0]), \
                np.arange(NC)
        else:
            gen, gen_idx = frames_rgb(r, FRUN), gi
        xs = np.r_[scx[si], cx[gi]]
        ys = np.r_[scy[si], cy[gi]]
        xs, ys = xs[np.isfinite(xs)], ys[np.isfinite(ys)]
        side = min(SIZE, max(96, max(xs.max() - xs.min(), ys.max() - ys.min()) + 64))
        xc, yc = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
        x0 = float(np.clip(xc - side / 2, 0, SIZE - side)); y0 = float(np.clip(yc - side / 2, 0, SIZE - side))
        crop = (x0, x0 + side, y0 + side, y0)
        bx = LEFT + i * (NC * FWd + BG_)
        for row, (frames, idx) in enumerate(((sim, si), (gen, gen_idx))):
            for j, t in enumerate(idx):
                ax = fig.add_axes([fx(bx + j * FWd), fy(TOPA - (row + 1) * FWd), fx(FWd), fy(FWd)])
                im = frames[t] if frames.ndim == 4 else np.repeat(frames[t][..., None], 3, axis=2)
                ax.imshow(im, extent=(0, SIZE, SIZE, 0), interpolation="bilinear")
                ax.set_xlim(crop[0], crop[1]), ax.set_ylim(crop[2], crop[3])
                off(ax)
                if row == 1 and gi[j] < k_given:
                    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc=GIVEN_SHADE[0],
                                           alpha=GIVEN_SHADE[1], ec="none", zorder=5))
                for sp in ax.spines.values():
                    sp.set_visible(True), sp.set_color("#afabab"), sp.set_linewidth(0.35)
        bg.add_patch(Rectangle((bx / W_IN, fy(TOPA - 2 * FWd)), fx(NC * FWd), fy(2 * FWd), fill=False,
                               ec="#8f8b8b", lw=0.5, transform=fig.transFigure, zorder=10))
        fig.text(fx(bx + NC * FWd / 2), fy(TOPA - 2 * FWd - 0.04), f"$g$ = {g:g},   $\\hat g$ = {num(r['theta_hat'])}",
                 ha="center", va="top", fontsize=7.3, color=NAVY)
        if i == 0:
            for j, t in enumerate(times):
                fig.text(fx(bx + (j + 0.5) * FWd), fy(TOPA + 0.025), f"{t:.2f} s", ha="center", va="bottom",
                         fontsize=5.8, color=SUB)
        out["clips"].append(dict(clip_id=r["clip_id"], theta=g, theta_hat=r["theta_hat"], r2=r["r2"], n_given=k_given,
                                 fit_end=fitted_window(r)[1], times_s=[round(float(t), 4) for t in times],
                                 frames_generated=gi.tolist(), frames_simulator=si.tolist(), simulator_n_frames=nsim,
                                 crop_px=[round(v, 1) for v in crop],
                                 generated_row="redrawn_from_track" if best in NO_FRAMES else "frames"))
    for row, lab in enumerate(("simulator", "generated,\ntracked" if best in NO_FRAMES else "generated")):
        fig.text(fx(LEFT - 0.04), fy(TOPA - (row + 0.5) * FWd), lab, ha="right", va="center",
                 fontsize=6.3, color=SUB, fontstyle="italic")
    letter(fig, fx(0.03), fy(TOPA + 0.17), "a", f"{label_name(best)}, frame channel ({FMODE[best]}, "
           f"{out['clips'][0]['n_given']} frames given), scene seed {seeds[0]}, noise seed {seeds[1]}")
    sx = LEFT + 3 * NC * FWd + 2 * BG_
    bg.add_patch(Rectangle((fx(sx - 0.62), fy(TOPA + 0.175)), fx(0.1), fy(0.08), fc=lighten(GIVEN_SHADE[0], 0.62),
                           ec="#afabab", lw=0.35, transform=fig.transFigure))
    fig.text(fx(sx - 0.49), fy(TOPA + 0.215), "given frames", ha="left", va="center", fontsize=6.3, color=SUB,
             fontstyle="italic")

    # plots, MWS Fig. 3: one legend row on top, glossy markers, labelled references, magenta call-out
    grid = sorted({r["theta"] for m in per for r in per[m]})
    PB, PH, PW = 0.36, 1.58, 1.0
    PX = (0.36, 1.75, 3.1, 4.5)
    hs = [glossy_handle(m) for m in FMODELS]
    labs = [f"{label_name(m)} ({FMODE[m]})" for m in FMODELS]
    hs += [Line2D([], [], color=SUB, lw=0.9), Line2D([], [], color=SUB, lw=0.7, ls=(0, (1, 1.3)), marker="o", ms=3.2,
                                                     mfc="white", mec=SUB, mew=0.6)]
    labs += ["frame channel", "text channel"]
    fig.legend(hs, labs, loc="upper center", bbox_to_anchor=(0.5, fy(2.37)), ncol=6, fontsize=6.4, handletextpad=0.2,
               columnspacing=0.8, borderaxespad=0, labelcolor=NAVY, handlelength=1.6)

    # (b) frame vs text channel
    ax = fig.add_axes([fx(PX[0]), fy(PB), fx(PW), fy(PH)])
    mws_axes(ax)
    ax.axvspan(5, 15, color=BANDC, lw=0, zorder=0)
    ref_line(ax, [0, 26], [0, 26])
    out["medians_frame"], out["medians_text"] = {}, {}
    for m in FMODELS:
        mf, mt = medians(per[m], grid), medians(txt[m], grid)
        out["medians_frame"][m] = dict(zip(map(str, grid), [None if not np.isfinite(x) else float(x) for x in mf]))
        out["medians_text"][m] = dict(zip(map(str, grid), [None if not np.isfinite(x) else float(x) for x in mt]))
        c = MSTYLE[m][0]
        ax.plot(grid, mt, color=c, lw=0.6, ls=(0, (1, 1.3)), alpha=0.9, zorder=3)
        glossy(ax, grid, mt, m, ms=3.0, hollow=True)
        ax.plot(grid, mf, color=c, lw=0.8, alpha=0.9, zorder=3)
        glossy(ax, grid, mf, m, ms=3.8)
    ax.set_xlim(0, 26), ax.set_ylim(-6, 26)
    ax.set_xticks([0, 10, 20]), ax.set_yticks([0, 10, 20])
    ax.set_xlabel("requested $g$ (m s$^{-2}$)", labelpad=1.2)
    ax.set_ylabel("median recovered $\\hat g$", labelpad=1.2)
    on_line(ax, 0, 0, 26, 26, "physics", frac=0.86, fs=6.5)
    ax.text(10, 25.3, "in range", ha="center", va="top", fontsize=6, color=SUB, fontstyle="italic")
    k7 = grid.index(7) if 7 in grid else 2
    yb = out["medians_frame"][best][str(grid[k7])]
    ax.text(0.8, 23.6, f"{label_name(best)}\n$\\beta$ = {out['beta_in']:.2f}", ha="left", va="top",
            fontsize=6.6, color=MAG, fontstyle="italic", fontweight="bold", linespacing=1.0)
    if yb is not None:
        ax.annotate("", xy=(grid[k7] - 0.25, yb + 0.9), xytext=(3.4, 17.6),
                    arrowprops=dict(arrowstyle="-|>", color=MAG, lw=0.7, shrinkA=0, shrinkB=1.5,
                                    connectionstyle="arc3,rad=0.15", mutation_scale=6))
    letter(fig, fx(PX[0] - 0.3), fy(PB + PH + 0.08), "b", "Frame vs text channel", fs=7.5)

    # (c, d) pair mode
    out["pair"] = {}
    for j, m in enumerate(("dynamicrafter", "wan22_i2v_a14b")):
        ax = fig.add_axes([fx(PX[1 + j]), fy(PB), fx(PW), fy(PH)])
        mws_axes(ax)
        rs = [r for r in per[m] if is_valid(r) and r["theta"] == 15 and r["scene_seed"] == 0]
        out["pair"][m] = []
        for r in sorted(rs, key=lambda r: r["noise_seed"]):
            cx, cy = track(r, "blob_cx"), track(r, "blob_cy")
            t = np.arange(len(cy)) * r["dt"]
            (px, py), (lx, ly) = pair_references(r)
            g0 = r["ground_row0"]
            ax.plot(t, fit_coordinate("projectile", cx, cy, g0), color=MSTYLE[m][0], lw=0.75, alpha=0.8, zorder=3)
            out["pair"][m].append(dict(clip_id=r["clip_id"], theta_hat=r["theta_hat"], noise_seed=r["noise_seed"]))
        if rs:
            hp, hl = fit_coordinate("projectile", px, py, g0), fit_coordinate("projectile", lx, ly, g0)
            ref_line(ax, t, hp)
            ax.plot(t, hl, color=SUB, lw=0.6, zorder=2)
            ax.plot([t[0], t[-1]], [hl[0], hl[-1]], "o", ms=3.4, mfc="white", mec=NAVY, mew=0.8, zorder=6)
            ax.autoscale_view()
            ax.set_xlim(ax.get_xlim()), ax.set_ylim(ax.get_ylim())
            kk = int(len(t) * 0.22)
            on_line(ax, t[kk - 1], hp[kk - 1], t[kk + 1], hp[kk + 1], "physics", frac=0.5, fs=6.4)
            on_line(ax, t[0], hl[0], t[-1], hl[-1], "constant speed", frac=0.64, color=SUB, fs=6.2, dy=-9)
            ax.text(0.96, 0.05, f"{len(rs)} clips, $g$ = 15", transform=ax.transAxes, fontsize=6.2, color=SUB,
                    fontstyle="italic", ha="right")
        ax.set_xlabel("time (s)", labelpad=1.2)
        if j == 0:
            ax.set_ylabel("height (px)", labelpad=1.2)
        letter(fig, fx(PX[1 + j] - (0.3 if j == 0 else 0.1)), fy(PB + PH + 0.08), "cd"[j],
               f"{label_name(m)}, pair", fs=7.5)
    # key-frame marker note
    fig.text(fx((PX[1] + PX[2] + PW) / 2), fy(0.02), "white circles: the two given key frames", ha="center",
             va="bottom", fontsize=6, color=SUB, fontstyle="italic")

    # (e) first second only
    ax = fig.add_axes([fx(PX[3]), fy(PB), fx(PW), fy(PH)])
    mws_axes(ax)
    path = os.path.join(REV, "results_v2", "window_sensitivity_clips.jsonl")
    wc = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    wc = [c for c in wc if c.get("run") == FRUN and c["system"] == "projectile"]
    ax.axvspan(5, 15, color=BANDC, lw=0, zorder=0)
    ref_line(ax, [0, 26], [0, 26])
    out["medians_window"] = {}
    for m in FMODELS:
        mw = medians([c for c in wc if c["model"] == m], grid)
        out["medians_window"][m] = dict(zip(map(str, grid), [None if not np.isfinite(x) else float(x) for x in mw]))
        ax.plot(grid, mw, color=MSTYLE[m][0], lw=0.8, alpha=0.9, zorder=3)
        glossy(ax, grid, mw, m, ms=3.8)
    ax.set_xlim(0, 26), ax.set_ylim(-6, 26)
    ax.set_xticks([0, 10, 20]), ax.set_yticks([0, 10, 20])
    ax.set_xlabel("requested $g$ (m s$^{-2}$)", labelpad=1.2)
    ax.set_ylabel("median $\\hat g$", labelpad=1.2)
    on_line(ax, 0, 0, 26, 26, "physics", frac=0.86, fs=6.5)
    letter(fig, fx(PX[3] - 0.3), fy(PB + PH + 0.08), "e", "First second only", fs=7.5)
    save(fig, "frame")
    man["frame"] = out


# --------------------------------------------------------------------------- graphical abstract
# Separate file for the journal (IVC guide: at least 1328 px wide, landscape, readable at a width of 13 cm).
# Drawn at 13 cm wide so the type sizes below are the sizes a reader sees. Reuses the teaser's clip (Wan2.2-I2V-A14B,
# g = 25) and the medians written by fig_teaser and fig_frame, so run those first (they are in the manifest).
GA_W_CM, GA_H_CM = 13.0, 6.0


def fig_graphical(man):
    from physweep.validity import centroid_track_above, shape_stats
    if "teaser" not in man or "frame" not in man:
        sys.exit("graphical abstract: run the teaser and frame figures first")
    te, fr_ = man["teaser"], man["frame"]
    assert te["model"] not in NO_FRAMES
    W, H = GA_W_CM / 2.54, GA_H_CM / 2.54
    fig = plt.figure(figsize=(W, H))
    bg = background(fig)
    fx, fy = (lambda i: i / W), (lambda i: i / H)
    out = dict(size_cm=[GA_W_CM, GA_H_CM])

    fig.text(0.5, fy(H - 0.06), "Do image-to-video generators realize a requested physical parameter?",
             ha="center", va="top", fontsize=9.5, fontweight="bold", color=NAVY)
    TOP = H - 0.42                                   # top of the three columns (inches)

    def head(x, n, text):
        fig.text(fx(x), fy(TOP), f"{n}", fontsize=9, fontweight="bold", fontstyle="italic", color=MAG, va="baseline")
        fig.text(fx(x + 0.13), fy(TOP), text, fontsize=8.5, fontweight="bold", color=NAVY, va="baseline")

    # ---- 1  ask: the conditioning frame and the two ways of giving the value
    clip = next(c for c in te["clips"] if c["theta"] == 25)
    r = next(x for x in records(te["model"]) if x["clip_id"] == clip["clip_id"])
    g = r["theta"]
    f0 = render_ground_truth("projectile", g, r["scene_seed"], r.get("style", "structured"))[0]
    head(0.06, 1, "Ask for a value")
    IMW = 0.82
    ax = fig.add_axes([fx(0.24), fy(TOP - 0.12 - IMW), fx(IMW), fy(IMW)])
    rounded_image(ax, np.repeat(f0[..., None], 3, axis=2), (0, SIZE, SIZE, 0), r=14, ec=SPINE, lw=0.6)
    ax.text(0.07, 0.93, "input frame", transform=ax.transAxes, ha="left", va="top", fontsize=7.2,
            color=SUB, fontstyle="italic", zorder=6)
    # quote the clip's own prompt, word for word (the full prompt is longer)
    quote = "25.0 meters per second squared" if g == 25 else None
    assert quote and quote in r["prompt"], "the quoted words must be in the shown clip's prompt"
    w = quote.split(" ")
    y = TOP - 0.12 - IMW - 0.1
    for lab, txt, dy in (("text", "“…acceleration\n" + " ".join(w[:3]) + "\n" + " ".join(w[3:]) + "…”", 0.0),
                         ("frames", "a motion that\nimplies it", 0.47)):
        fig.text(fx(0.06), fy(y - dy), lab, fontsize=7.6, fontweight="bold", color=GEN, va="top")
        fig.text(fx(0.56), fy(y - dy), txt, fontsize=7.6, color=NAVY, va="top", linespacing=1.05)
    assert "acceleration " + quote in r["prompt"]
    out["ask"] = dict(clip_id=r["clip_id"], model=r["model"], theta=g, scene_seed=r["scene_seed"],
                      quoted="…acceleration " + quote + "…")

    # arrow 1 -> 2 with the generators
    n_models = len(te["medians"])
    bg.annotate("", xy=(fx(1.42), fy(TOP - 0.62)), xytext=(fx(1.2), fy(TOP - 0.62)),
                arrowprops=dict(arrowstyle="-|>", color=MAG, lw=1.0, mutation_scale=8))

    # ---- 2  generate and measure: physics vs generated, same times, same crop (as in the teaser)
    head(1.45, 2, f"{WORDS.get(n_models, n_models).capitalize()} generators, then measure")
    times = np.asarray(te["snapshot_times_s"])
    fr_p, x0, yp, t_floor = free_fall(r["scene_seed"], g, times)
    fg = frames_rgb(r)
    dt = r.get("dt") or 1.0 / r["fps"]
    idx = np.minimum(np.round(times / dt).astype(int), len(fg) - 1)
    cx = track(r, "blob_cx")
    xs = [x0] + list(cx[idx][np.isfinite(cx[idx])])
    xc = 0.5 * (min(xs) + max(xs))
    ytop, ybot = yp[0] - 26, R.GROUND_Y + 16
    half = max(0.36 * (ybot - ytop), 0.5 * (max(xs) - min(xs)) + 22)
    crop = (xc - half, xc + half, ybot, ytop)
    TW = 0.72
    THt = TW * (ybot - ytop) / (2 * half)
    for k, (img, lab, col) in enumerate(((faded_strobe(fr_p, np.arange(len(times))), "physics", SUB),
                                         (faded_strobe(fg, idx), "generated", GEN))):
        xl = 1.5 + k * (TW + 0.07)
        ax = fig.add_axes([fx(xl), fy(TOP - 0.2 - THt), fx(TW), fy(THt)])
        rounded_image(ax, img, crop, r=8)
        ax.plot([crop[0] + 3, crop[1] - 3], [yp[0], yp[0]], color=REL, lw=0.8, ls=(0, (2.4, 1.6)), zorder=3)
        fig.text(fx(xl + TW / 2), fy(TOP - 0.17), lab, ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                 fontstyle="italic", color=col)
        val = f"asked $g$ = {g:g}" if k == 0 else f"recovered $\\hat g$ = {num(r['theta_hat'])}"
        fig.text(fx(xl + TW / 2), fy(TOP - 0.25 - THt), val, ha="center", va="top", fontsize=7.4,
                 fontweight="bold", color=NAVY if k == 0 else GEN)
    fig.text(fx(1.5 + TW + 0.035), fy(TOP - 0.25 - THt - 0.17), f"the same {times[-1]:.2f} s, faint to dark",
             ha="center", va="top", fontsize=7, fontstyle="italic", color=SUB)
    steps = ("track", "fit", "validity checks")
    xs_ = 1.45
    yb = TOP - 0.25 - THt - 0.52
    for k, s in enumerate(steps):
        w = 0.08 + 0.056 * len(s)
        bg.add_patch(FancyBboxPatch((fx(xs_), fy(yb - 0.1)), fx(w), fy(0.2), boxstyle="round,pad=0,rounding_size=0.02",
                                    fc=CARD, ec=CARD_EC, lw=0.6, transform=fig.transFigure))
        fig.text(fx(xs_ + w / 2), fy(yb), s, ha="center", va="center", fontsize=7.6, color=NAVY)
        if k < len(steps) - 1:
            bg.annotate("", xy=(fx(xs_ + w + 0.09), fy(yb)), xytext=(fx(xs_ + w + 0.01), fy(yb)),
                        arrowprops=dict(arrowstyle="-|>", color=SUB, lw=0.7, mutation_scale=6))
        xs_ += w + 0.1
    out["clip"] = dict(clip_id=r["clip_id"], model=r["model"], theta=g, theta_hat=r["theta_hat"],
                       window_s=float(times[-1]), floor_time_physics_s=round(float(t_floor), 4), crop_px=list(crop))

    # ---- 3  result: median recovered g vs requested g
    head(3.3, 3, "What comes out")
    ax = fig.add_axes([fx(3.62), fy(0.42), fx(1.42), fy(TOP - 0.62)])
    mws_axes(ax)
    ax.tick_params(labelsize=7.5)
    grid = sorted(float(k) for k in te["medians"][te["model"]])
    ref_line(ax, [0, 26], [0, 26])
    for m, med in te["medians"].items():
        ax.plot(grid, [med[f"{t:g}"] if med[f"{t:g}"] is not None else np.nan for t in grid], color="#9aa3b5",
                lw=0.8, zorder=3)
    best = fr_["model"]
    mf = [fr_["medians_frame"][best][f"{t:g}"] for t in grid]
    ax.plot(grid, [np.nan if v is None else v for v in mf], color=MSTYLE[best][0], lw=1.6, zorder=4)
    glossy(ax, grid, [np.nan if v is None else v for v in mf], best, ms=4.2)
    ax.set_xlim(0, 26), ax.set_ylim(-9, 26)
    ax.set_xticks([0, 10, 20]), ax.set_yticks([0, 10, 20])
    ax.set_xlabel("requested $g$ (m/s²)", fontsize=8, labelpad=1)
    ax.set_ylabel("recovered $\\hat g$ (median)", fontsize=8, labelpad=1)
    on_line(ax, 0, 0, 26, 26, "physics", frac=0.8, fs=7.5)
    lo, hi = te["others_range"]
    n_frame = len(FRAME_MODELS)
    ax.text(25.5, -2.0, f"named in text: {WORDS[n_models - 1]} of {WORDS[n_models]}\nstay at {num(lo, 1)} to {num(hi, 1)}",
            ha="right", va="top", fontsize=7.4, color=SUB, fontweight="bold", linespacing=1.0)
    exc = te["medians"][te["others_excluded"]]
    xe = 21.6                                        # above its falling tail, between it and the LTX-2 line
    ye = float(np.interp(xe - 4, [15, 25], [exc["15"], exc["25"]])) + 0.6
    ax.text(xe, ye, "one partial\nexception", ha="center", va="bottom", fontsize=6.6, color=SUB,
            fontstyle="italic", linespacing=1.0)
    ax.text(0.8, 24.6, f"shown in frames:\n{label_name(best)}, best of {WORDS[n_frame]},\n$\\beta$ = {fr_['beta_in']:.2f}",
            ha="left", va="top", fontsize=7.4, color=MSTYLE[best][0], fontweight="bold", linespacing=1.0)
    out["result"] = dict(text_models=n_models, text_others=n_models - 1, text_others_range=[lo, hi],
                         text_excluded=te["others_excluded"], frame_model=best, frame_models=n_frame,
                         frame_beta_in=fr_["beta_in"])
    W_PX = int(round(W * 600))
    for ext in ("pdf", "png", "tif"):
        kw = dict(dpi=600) if ext != "pdf" else {}
        if ext == "tif":
            kw["pil_kwargs"] = dict(compression="tiff_lzw")
        fig.savefig(os.path.join(FIGDIR, f"graphical_abstract.{ext}"), **kw)
    plt.close(fig)
    out["png_px"] = [W_PX, int(round(H * 600))]
    print(f"wrote figures/graphical_abstract.pdf/.png/.tif ({W_PX} px wide)")
    man["graphical"] = out


def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGDIR, f"fig_{name}.{ext}"))
    plt.close(fig)
    print(f"wrote figures/fig_{name}.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("figures", nargs="*", default=["teaser", "pipeline", "scenes", "trackers", "failures", "photo", "frame"])
    a = ap.parse_args()
    path = os.path.join(FIGDIR, "figures_manifest.json")
    manifest = json.load(open(path)) if os.path.exists(path) else {}
    manifest["selection_rules"] = SELECTION
    for name in a.figures:
        globals()[f"fig_{name}"](manifest)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=1, default=float)


if __name__ == "__main__":
    main()
