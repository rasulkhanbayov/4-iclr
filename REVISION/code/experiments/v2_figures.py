#!/usr/bin/env python3
"""
Step 10: figures from real generated frames (review items T1/M3: the v1 paper showed no frame; N3/K4: the
v1 figures were AI-drawn or unreadable). CPU only; needs matplotlib (envs/fig, see env/fig.pip-freeze.txt).

  teaser    (a) motion trails of real clips for a low, Earth and high requested g, one model, one seed pair;
            (b) median recovered g vs requested g, projectile, every model (valid clips).
  scenes    the conditioning scene of each system in the structured and shaded styles, plus the simulated
            motion (what the requested parameter does in the renderer).
  failures  one example per validity failure, with the blob track overlaid.
  trackers  clips on which the blob tracker and CoTracker3 disagree, both tracks overlaid.
  frame     frame-implied channel (run main_frame): real clips of the most faithful model, median g_hat in the
            frame vs text channel, pair-mode timing against the true and constant-speed motion, and the
            scene-duration window (needs results_v2/window_sensitivity_clips.jsonl).

Every clip shown is chosen by a fixed rule (stated in SELECTION below and in each caption), not by eye. The
chosen clip ids and every number printed on a figure are written to figures/figures_manifest.json, so the
captions can be checked against the data (and registered in reproduce_numbers.py).

Usage:  python experiments/v2_figures.py [teaser scenes failures trackers frame]   (default: all)
Writes: <REVISION>/figures/fig_<name>.pdf and .png, figures/figures_manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE_DIR)

import imageio.v2 as iio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from physweep.conditioning import render_ground_truth
from physweep.fits import contact_index
from physweep.runio import load_latest, raw_files

REV = os.path.dirname(CODE_DIR)
FIGDIR = os.environ.get("PHYSWEEP_FIGDIR", os.path.join(REV, "figures"))   # override: previews
OUT_ROOT = os.environ.get("PHYSWEEP_OUT", os.path.join(REV, "runs"))
RUN = "main_text"
SIZE = 256                                       # analysis frames: centre square crop, 256 x 256 (generators.py)
FULL_W, COL_W = 7.0, 3.4                         # inches: two-column and one-column figure widths
MODEL_NAMES = {
    "cogvideox": "CogVideoX-5B", "cogvideox15_i2v": "CogVideoX1.5-5B", "cosmos2_2b": "Cosmos-Predict2-2B",
    "dynamicrafter": "DynamiCrafter", "hunyuan15_i2v": "HunyuanVideo-1.5", "ltx": "LTX-Video",
    "ltx2": "LTX-2", "wan22_i2v_a14b": "Wan2.2-I2V-A14B", "wan22_ti2v_5b": "Wan2.2-TI2V-5B"}
SYSTEM_NAMES = {"projectile": "projectile", "bouncing_ball": "bouncing ball", "inclined_slide": "inclined slide"}
SELECTION = {
    "teaser_model": "the model with the most valid projectile clips in main_text",
    "teaser_seeds": "the first (scene seed, noise seed), in seed order, at which g = 1.6, 9.8 and 25 are all valid",
    "multiple_objects": "invalid_shape with a multiple/missing-object failure: most components in a frame",
    "unstable_size": "invalid_shape with only a size failure: largest area ratio to frame 0",
    "camera": "invalid_camera: largest floor-line shift",
    "static": "invalid_static: smallest maximum displacement",
    "fit": "invalid_fit with a clean single object of stable size, tracked in >= 95% of frames: lowest R^2",
    "trackers": "all valid clips whose second tracker disagrees, ordered by relative difference of the two estimates",
    "photo_clips": "photo_text, Wan2.2-I2V-A14B: the first (scene seed, noise seed), in seed order, at which g = 1.6, "
                   "9.8 and 25 are all valid",
    "pipeline": "the teaser's g = 1.6 clip (Wan2.2-I2V-A14B, main_text, scene seed 0, noise seed 1000)",
}
# --------------------------------------------------------------------------- house style (2026-12-03)
# Modelled on the figures of the three closest papers, at the authors' request:
#   Thozhiyoor et al. 2025, "Objects in generated videos are slower than they appear": stroboscopic composites
#     at equal times with the physical reference first, labels under the images, dashed expected position;
#   Li et al. 2026, "Motion Without State": serif type, bold-italic panel letters followed by a title, one colour
#     and marker per model, labels on the curves, pill-shaped row tags, light-to-dark snapshots, dashed physical path;
#   Li et al. 2026, "PhysResponse": numbered pipeline panels, time labels over rows of frames, check badges.
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300})
INK, ACCENT, GOLD, BLUE, BAND = "#222222", "#b0103a", "#c8900e", "#2f6db5", "0.93"
MSTYLE = {"cogvideox": ("#3aa39b", "^"), "cogvideox15_i2v": ("#2f6db5", "v"), "cosmos2_2b": ("#707070", "p"),
          "dynamicrafter": ("#e07b39", "o"), "hunyuan15_i2v": ("#8a5cc2", "D"), "ltx": ("#7fb8e0", "s"),
          "ltx2": ("#1b3f73", "h"), "wan22_i2v_a14b": ("#c2408c", "<"), "wan22_ti2v_5b": ("#c9a227", ">")}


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


def trail(frames, idx):
    """Stroboscopic image: per-pixel minimum over the chosen frames (the ball is the darkest object)."""
    return frames[idx].min(axis=0)


def label_name(m):
    return MODEL_NAMES.get(m, m)


# --------------------------------------------------------------------------- style helpers

def num(v, d=2):
    """Number with a typographic minus sign."""
    return f"{v:.{d}f}".replace("-", "\u2212")


def lighten(c, f=0.88):
    from matplotlib.colors import to_rgb
    return tuple(f + (1 - f) * v for v in to_rgb(c))


def mkw(m, ms=3.2, lw=0.9, hollow=False):
    """Line, marker and colour of model m, the same in every figure."""
    c, mk = MSTYLE[m]
    return dict(color=c, marker=mk, ms=ms, lw=lw, mfc="white" if hollow else c, mec=c, mew=0.7)


def letter(where, x, y, ch, title="", fs=8, transform=None, **kw):
    """Bold-italic panel letter followed by a plain title ("a  Gain and phase")."""
    from matplotlib.transforms import offset_copy
    fig = where if hasattr(where, "add_axes") else where.figure
    tr = transform or (fig.transFigure if where is fig else where.transAxes)
    put = fig.text if where is fig else where.text
    put(x, y, ch, transform=tr, fontsize=fs, fontweight="bold", fontstyle="italic", va="bottom", ha="left", **kw)
    if title:
        put(x, y, title, transform=offset_copy(tr, fig=fig, x=fs * 0.9, units="points"), fontsize=fs - 0.5,
            va="bottom", ha="left", **kw)


def show(ax, im, extent=(0, SIZE, SIZE, 0)):
    ax.imshow(im, extent=extent, interpolation="bilinear")
    ax.set_xlim(extent[0], extent[1]), ax.set_ylim(extent[2], extent[3])
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def badge(ax, text, loc="tr", fc="#1d2330", color="white", fs=6.3, alpha=0.8, italic=True, bold=True):
    x, ha = (0.965, "right") if loc[1] == "r" else (0.035, "left")
    y, va = (0.955, "top") if loc[0] == "t" else (0.045, "bottom")
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=fs, color=color,
            fontstyle="italic" if italic else "normal", fontweight="bold" if bold else "normal", zorder=5,
            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.3", fc=fc, ec="none", alpha=alpha))


def under(ax, text, fs=7, color=INK, dy=-0.035, **kw):
    ax.text(0.5, dy, text, transform=ax.transAxes, ha="center", va="top", fontsize=fs, color=color, **kw)


def pill(fig, x, y, text, color, rotation=0, fs=6.5, ha="center"):
    """Rounded row/column tag with a coloured border ("local response" tags)."""
    fig.text(x, y, text, ha=ha, va="center", rotation=rotation, fontsize=fs, color=color, fontstyle="italic",
             bbox=dict(boxstyle="round,pad=0.32,rounding_size=0.75", fc=lighten(color), ec=color, lw=0.7))


def on_line(ax, x0, y0, x1, y1, text, frac=0.78, color="0.25", fs=6.3, dy=4):
    """Italic label written along the segment (x0, y0)-(x1, y1), just above it."""
    from matplotlib.transforms import offset_copy
    p, q = ax.transData.transform((x0, y0)), ax.transData.transform((x1, y1))
    ang = np.degrees(np.arctan2(q[1] - p[1], q[0] - p[0]))
    x, y = x0 + frac * (x1 - x0), y0 + frac * (y1 - y0)
    ax.text(x, y, text, rotation=ang, rotation_mode="anchor", ha="center", va="bottom", fontsize=fs, color=color,
            fontstyle="italic", transform=offset_copy(ax.transData, fig=ax.figure, y=dy * 0.3, units="points"))


def in_range_band(ax, lo=5, hi=15, label=True, y=0.97):
    ax.axvspan(lo, hi, color=BAND, lw=0, zorder=0)
    if label:
        ax.text((lo + hi) / 2, y, "in range", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=6, color="0.4", fontstyle="italic")


def model_handles(ms):
    from matplotlib.lines import Line2D
    return [Line2D([], [], ls="none", **mkw(m, ms=3.6)) for m in ms], [label_name(m) for m in ms]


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


# --------------------------------------------------------------------------- figures

def fig_teaser(manifest):
    """(a) The request read literally (free fall from rest under g, top) against the generated clip (bottom), both
    at the same equal times over the 0.71 s a ball needs to reach the floor under 9.8 m s^-2 (the reference of
    Thozhiyoor et al.); (b) median recovered g vs requested g, projectile, every model (valid clips)."""
    per = {m: [r for r in records(m) if r["system"] == "projectile"] for m in models()}
    best = max(per, key=lambda m: (sum(is_valid(r) for r in per[m]), m))
    ok = {(r["scene_seed"], r["noise_seed"], r["theta"]): r for r in per[best] if is_valid(r)}
    gs = (1.6, 9.8, 25)
    seeds = next((s, z) for s in range(4) for z in range(1000, 1004) if all((s, z, g) in ok for g in gs))
    chosen = [ok[(seeds[0], seeds[1], g)] for g in gs]
    _, _, _, t_earth = free_fall(seeds[0], 9.8, [0.0])
    times = np.linspace(0, t_earth, 8)

    fig = plt.figure(figsize=(FULL_W, 2.62))
    L, W, H, GAP, BOT = 0.052, 0.143, 0.143 * FULL_W / 2.62, 0.006, 0.105
    out = dict(model=best, scene_seed=seeds[0], noise_seed=seeds[1], clips=[], window_s=float(t_earth),
               snapshot_times_s=times.round(4).tolist())
    for i, r in enumerate(chosen):
        g = r["theta"]
        x = L + i * (W + GAP)
        ph = fig.add_axes([x, BOT + H + GAP, W, H])
        fr, x0, y, t_floor = free_fall(r["scene_seed"], g, times)
        show(ph, faded_strobe(fr, np.arange(len(times))))
        badge(ph, f"floor at {t_floor:.2f} s", "tr", fs=5.8)
        ge = fig.add_axes([x, BOT, W, H])
        fg = frames_rgb(r)
        dt = r.get("dt") or 1.0 / r["fps"]
        idx = np.minimum(np.round(times / dt).astype(int), len(fg) - 1)
        show(ge, faded_strobe(fg, idx))
        ge.plot([x0, x0], [y[0], y[-1]], color=INK, ls=(0, (2, 1.6)), lw=0.7)          # the physical path
        ge.plot([x0 - 17, x0 + 17], [y[-1], y[-1]], color=ACCENT, ls=(0, (2.2, 1.2)), lw=1.0)  # where physics is at the end
        a, b = fitted_window(r)
        cy = track(r, "blob_cy")
        hit = r["system"] == "projectile" and b < r["n_frames_out"] and np.isfinite(cy[:b]).any()
        badge(ge, f"floor at {b * dt:.2f} s" if hit else "no floor contact", "tr", fs=5.8)
        badge(ge, f"$\\hat g$ = {num(r['theta_hat'])}", "br", fc=GOLD, fs=6.3, alpha=0.95)
        under(ge, f"requested $g$ = {g:g} m s$^{{-2}}$", fs=7)
        out["clips"].append(dict(clip_id=r["clip_id"], theta=g, theta_hat=r["theta_hat"], r2=r["r2"],
                                 frames_shown=idx.tolist(), floor_time_physics_s=round(t_floor, 4),
                                 floor_time_generated_s=round(b * dt, 4) if hit else None,
                                 physics_end_y_px=round(float(y[-1]), 2)))
    pill(fig, L - 0.026, BOT + 1.5 * H + GAP, "physics", INK, rotation=90)
    pill(fig, L - 0.026, BOT + 0.5 * H, "generated", ACCENT, rotation=90)
    letter(fig, L - 0.045, BOT + 2 * H + GAP + 0.035, "a",
           f"{label_name(best)}, scene seed {seeds[0]}, noise seed {seeds[1]}")
    fig.text(L + 3 * W + 2 * GAP, BOT + 2 * H + GAP + 0.035, f"snapshots every {times[1]:.2f} s for {t_earth:.2f} s",
             ha="right", va="bottom", fontsize=6.2, color="0.35", fontstyle="italic")

    ax = fig.add_axes([0.585, 0.175, 0.215, 0.675])
    grid = sorted({r["theta"] for m in per for r in per[m]})
    in_range_band(ax)
    out["medians"] = {}
    for m in sorted(per):
        med = medians(per[m], grid)
        out["medians"][m] = dict(zip(map(str, grid), [None if not np.isfinite(v) else float(v) for v in med]))
        ax.plot(grid, med, **mkw(m))
    ax.plot([0, 26], [0, 26], color=INK, ls=(0, (4, 2.5)), lw=0.8, zorder=1)
    ax.set_xlim(0, 26), ax.set_ylim(-3, 26)
    ax.set_xlabel("requested $g$ (m s$^{-2}$)", labelpad=1.5), ax.set_ylabel("median recovered $\\hat g$", labelpad=1.5)
    on_line(ax, 0, 0, 26, 26, "physics, $\\hat g = g$", frac=0.68)
    letter(ax, -0.25, 1.04, "b", "All nine generators, valid clips")
    others = [v for m in per if m != "hunyuan15_i2v" for v in out["medians"][m].values() if v is not None]
    out["others_range"] = [min(others), max(others)] if others else None
    if others:
        ax.text(24.2, max(others) + 1.2, f"other eight: {num(min(others), 1)} to {num(max(others), 1)}", ha="right",
                va="bottom", fontsize=6.2, color=ACCENT, fontstyle="italic", fontweight="bold")
    fig.legend(*model_handles(sorted(per)), loc="center left", bbox_to_anchor=(0.815, 0.51), handletextpad=0.2,
               labelspacing=0.55, borderaxespad=0, fontsize=6.4)
    save(fig, "teaser")
    manifest["teaser"] = out


SYM = {"projectile": "g", "bouncing_ball": "e", "inclined_slide": "\\mu"}
COORD_LABEL = {"projectile": "height (px)", "bouncing_ball": "height (px)", "inclined_slide": "along slope (px)"}


def fit_coordinate(system, cx, cy, ground_row):
    """The coordinate the fit reads theta from: height above the floor, or distance along the slope."""
    if system == "inclined_slide":
        from physweep.design import load_cfg
        a = np.deg2rad(load_cfg()["systems"]["inclined_slide"]["incline_deg"])
        return (cx - cx[0]) * np.cos(a) + (cy - cy[0]) * np.sin(a)
    return ground_row - cy


def fig_scenes(manifest):
    """Each system: its conditioning frame in both styles, then the simulator's own clip for three parameter values
    as light-to-dark snapshots with the path dashed (what the requested parameter does in the renderer)."""
    import v2_figure_options as FO
    systems = ("projectile", "bouncing_ball", "inclined_slide")
    thetas = {"projectile": (1.6, 9.8, 25), "bouncing_ball": (0.35, 0.6, 0.9), "inclined_slide": (0.1, 0.4, 1.0)}
    fig = plt.figure(figsize=(FULL_W, 4.05))
    L, W, GAP, TOP = 0.105, 0.166, 0.005, 0.905
    H = W * FULL_W / 4.05
    for i, sname in enumerate(systems):
        y = TOP - (i + 1) * H - i * 0.012
        for j, style in enumerate(("structured", "shaded")):
            ax = fig.add_axes([L + j * (W + GAP), y, W, H])
            show(ax, np.repeat(render_ground_truth(sname, thetas[sname][1], 0, style)[0][..., None], 3, axis=2))
        for k, th in enumerate(thetas[sname]):
            ax = fig.add_axes([L + 2 * (W + GAP) + 0.018 + k * (W + GAP), y, W, H])
            fr, cx, cy, g0 = FO.sim(sname, th, seed=0)
            show(ax, faded_strobe(fr, np.unique(np.linspace(0, len(fr) - 1, 9).round().astype(int))))
            ax.plot(cx, cy, color=INK, ls=(0, (2, 1.6)), lw=0.6)
            badge(ax, f"${SYM[sname]}$ = {th:g}", "tr", fs=6.5)
            if sname == "bouncing_ball":                 # 15 px drop: the strobe alone is unreadable, so plot height
                ia = ax.inset_axes([0.07, 0.30, 0.86, 0.36])
                tt = np.arange(len(cy)) / 24.0
                ia.plot(tt, g0 - cy, color=INK, lw=0.8)
                ia.set_xlim(0, tt[-1]), ia.set_ylim(0, None)
                ia.set_xticks([]), ia.set_yticks([])
                ia.patch.set_alpha(0)
                for sp in ("top", "right"):
                    ia.spines[sp].set_visible(False)
                for sp in ("left", "bottom"):
                    ia.spines[sp].set_linewidth(0.5), ia.spines[sp].set_color("0.45")
                ia.text(0.0, 1.02, "height", transform=ia.transAxes, fontsize=5.4, color="0.35", va="bottom",
                        fontstyle="italic")
                ia.text(1.0, -0.05, "1 s", transform=ia.transAxes, fontsize=5.4, color="0.35", ha="right",
                        va="top", fontstyle="italic")
        pill(fig, 0.055, y + H / 2, SYSTEM_NAMES[sname], [INK, BLUE, ACCENT][i], fs=6.8)
        fig.text(0.055, y + H / 2 - 0.06, f"sweeps ${SYM[sname]}$", ha="center", va="center", fontsize=6.2,
                 color="0.35", fontstyle="italic")
    xm = L + 2 * (W + GAP) + 0.018
    letter(fig, L, TOP + 0.022, "a", "First frame: structured (all runs), shaded (ablation)")
    letter(fig, xm, TOP + 0.022, "b", "Simulated clip, 1 s, for three values")
    save(fig, "scenes")
    manifest["scenes"] = dict(scene_seed=0, thetas=thetas, frame_rate=24,
                              note="right: nine frames of the simulator's own 24-frame, 1 s clip, earlier frames "
                                   "fainter, centroid path dashed; bouncing ball also height above the floor over "
                                   "the clip (inset), since its drop is 15 px")


def pick_failures():
    allr = [dict(r, model=m) for m in models() for r in records(m) if "error" not in r]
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


def frame_tag(ax, t):
    ax.text(0.03, 0.97, f"frame {t}", transform=ax.transAxes, va="top", ha="left", fontsize=6,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.8))


FAIL_SHOW = {"multiple_objects": ("invalid_shape", "extra objects"), "unstable_size": ("invalid_shape", "ball grows"),
             "camera": ("invalid_camera", "camera moves"), "static": ("invalid_static", "no motion"),
             "fit": ("invalid_fit", "motion does not fit")}


def diag(kind, r):
    return {"multiple_objects": f"up to {r['max_components']} objects\nin one frame",
            "unstable_size": f"area up to {r['max_area_ratio']:.1f}$\\times$\nits first-frame area",
            "camera": f"floor line moves\n{r['ground_row_shift']} px",
            "static": f"ball moves at most\n{r['max_displacement_px']:.1f} px",
            "fit": f"fit $R^2$ = {num(r['r2'])}"}[kind]


def fig_failures(manifest):
    """One example per validity failure (rule in SELECTION), laid out as clip | frames | what fails."""
    from matplotlib.patches import FancyBboxPatch
    sel = pick_failures()
    kinds = [k for k in ("multiple_objects", "unstable_size", "camera", "static", "fit") if sel.get(k)]
    FH, HEAD = 1.02, 0.3
    FIGH = FH * len(kinds) + HEAD
    fig = plt.figure(figsize=(FULL_W, FIGH))
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 1), bg.set_ylim(0, 1), bg.axis("off")
    hh = FH / FIGH
    W = hh * 0.94 * FIGH / FULL_W
    X0, GAP = 0.205, 0.004
    top = 1 - HEAD / FIGH
    out = {}
    for i, k in enumerate(kinds):
        r = sel[k]
        y = top - (i + 1) * hh + 0.03 * hh
        fr = frames_rgb(r)
        idx = np.linspace(0, len(fr) - 1, 4).round().astype(int)
        cx, cy = track(r, "blob_cx"), track(r, "blob_cy")
        dt = r.get("dt") or 1.0 / r["fps"]
        for j, t in enumerate(idx):
            ax = fig.add_axes([X0 + j * (W + GAP), y, W, hh * 0.94])
            show(ax, fr[t])
            ax.plot(cx[:t + 1], cy[:t + 1], color=ACCENT, lw=0.8)
            badge(ax, f"$t$ = {t * dt:.2f} s", "tl", fc="white", color=INK, fs=5.6, alpha=0.85, bold=False,
                  italic=False)
            if j == 3:
                ax.text(0.92, 0.89, "\u2717", transform=ax.transAxes, ha="center", va="center", color="white",
                        fontsize=7, fontweight="bold", family="DejaVu Sans",
                        bbox=dict(boxstyle="circle,pad=0.18", fc=ACCENT, ec="white", lw=0.6))
        lab, short = FAIL_SHOW[k]
        bg.add_patch(FancyBboxPatch((0.012, y + 0.06 * hh), 0.18, 0.82 * hh, boxstyle="round,pad=0,rounding_size=0.012",
                                    fc="#f5f6fa", ec="0.75", lw=0.6))
        bg.text(0.102, y + 0.72 * hh, short, ha="center", va="center", fontsize=8, fontweight="bold")
        bg.text(0.102, y + 0.5 * hh, label_name(r["model"]), ha="center", va="center", fontsize=6.6,
                color=MSTYLE[r["model"]][0], fontweight="bold")
        bg.text(0.102, y + 0.32 * hh, f"{SYSTEM_NAMES[r['system']]}, ${SYM[r['system']]}$ = {r['theta']:g}",
                ha="center", va="center", fontsize=6.4, fontstyle="italic")
        bg.text(0.102, y + 0.15 * hh, lab, ha="center", va="center", fontsize=5.8, color=ACCENT,
                family="DejaVu Sans Mono")
        xr = X0 + 4 * (W + GAP) + 0.01
        bg.add_patch(FancyBboxPatch((xr, y + 0.06 * hh), 0.985 - xr, 0.82 * hh,
                                    boxstyle="round,pad=0,rounding_size=0.012", fc=lighten(ACCENT, 0.93), ec=ACCENT,
                                    lw=0.6))
        bg.text((xr + 0.985) / 2, y + 0.47 * hh, diag(k, r), ha="center", va="center", fontsize=7, color=ACCENT,
                fontstyle="italic", fontweight="bold", linespacing=1.25)
        out[k] = dict(clip_id=r["clip_id"], model=r["model"], system=r["system"], theta=r["theta"],
                      label=r["label"], rule=SELECTION[k], shown=describe(k, r), frames_shown=idx.tolist())
    for x, t in ((0.102, "Clip"), (X0 + 2 * (W + GAP), "Frames, blob track in red"),
                 ((X0 + 4 * (W + GAP) + 0.01 + 0.985) / 2, "What fails")):
        bg.text(x, top + 0.012, t, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    save(fig, "failures")
    manifest["failures"] = out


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


def fig_trackers(manifest, n_show=6):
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
    if not rows:
        return
    n = len(rows)
    fig = plt.figure(figsize=(FULL_W, 3.3))
    L, R_, GAP = 0.06, 0.995, 0.012
    W = (R_ - L - (n - 1) * GAP) / n
    H = W * FULL_W / 3.3
    IMTOP = 0.83
    out = dict(n_disagree=n_all, n_valid=n_valid, shown=[])
    cols = (("blob", ACCENT, "-", "blob centroid"), ("cot", BLUE, (0, (2.2, 1.3)), "CoTracker3"))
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
        ax = fig.add_axes([x, IMTOP - H, W, H])
        show(ax, faded_strobe(fr, idx))
        for key, col, ls, name in cols:
            ax.plot(track(r, f"{key}_cx")[:ends[key]], track(r, f"{key}_cy")[:ends[key]], color=col, lw=1.0, ls=ls)
        badge(ax, f"${SYM[r['system']]}$ = {r['theta']:g}", "tr", fs=6.2)
        fig.text(x + W / 2, IMTOP + 0.045, label_name(r["model"]), ha="center", va="bottom", fontsize=7,
                 fontweight="bold", color=MSTYLE[r["model"]][0])
        fig.text(x + W / 2, IMTOP + 0.038, SYSTEM_NAMES[r["system"]], ha="center", va="top", fontsize=6.3,
                 fontstyle="italic", color="0.3")
        ax.text(0.49, -0.035, f"blob {num(r['theta_hat'])}", transform=ax.transAxes, ha="right", va="top",
                fontsize=6.4, color=ACCENT, fontweight="bold")
        ax.text(0.53, -0.035, f"CoTr. {num(r['cot_theta_hat'])}", transform=ax.transAxes, ha="left", va="top",
                fontsize=6.4, color=BLUE, fontweight="bold")
        ax = fig.add_axes([x + 0.032, 0.11, W - 0.036, IMTOP - H - 0.215])
        for key, col, ls, name in cols:
            u = fit_coordinate(r["system"], track(r, f"{key}_cx"), track(r, f"{key}_cy"), r["ground_row0"])
            ax.plot(np.arange(nf) * dt, u, color=col, lw=0.9, ls=ls)
            if ends[key] < nf:
                ax.axvline((ends[key] - 0.5) * dt, color=col, ls=":", lw=0.8)
        ax.set_xlabel("time (s)", labelpad=1)
        ax.set_ylabel(COORD_LABEL[r["system"]], labelpad=1, fontsize=6.5)
        ax.tick_params(labelsize=5.8)
        out["shown"].append(dict(clip_id=r["clip_id"], model=r["model"], system=r["system"], theta=r["theta"],
                                 theta_hat_blob=r["theta_hat"], theta_hat_cotracker=r["cot_theta_hat"],
                                 fit_end_frame_blob=int(ends["blob"]), fit_end_frame_cotracker=int(ends["cot"]),
                                 n_frames=int(nf), **same_window_estimates(r, ends, dt)))
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=c, ls=ls, lw=1.1) for _, c, ls, _ in cols] +
               [Line2D([], [], color="0.3", ls=":", lw=0.9)],
               [n_ for *_, n_ in cols] + ["floor contact"], loc="upper right", bbox_to_anchor=(0.995, 1.005),
               ncol=3, fontsize=6.5, handlelength=2.2, columnspacing=1.2)
    letter(fig, 0.008, 0.955, "a", "Both tracks over the fitted frames, estimate of each below")
    letter(fig, 0.008, IMTOP - H - 0.075, "b", "The fitted coordinate over time")
    save(fig, "trackers")
    manifest["trackers"] = out


FRAME_RUN = "main_frame"
FRAME_MODELS = ("ltx2", "cosmos2_2b", "dynamicrafter", "wan22_i2v_a14b")
FRAME_MODE = {"ltx2": "prefix", "cosmos2_2b": "prefix", "dynamicrafter": "pair", "wan22_i2v_a14b": "pair"}
SELECTION.update({
    "frame_model": "frame channel: the model with the largest in-range slope on valid projectile clips",
    "frame_seeds": "as for the teaser: first (scene seed, noise seed) at which g = 1.6, 9.8 and 25 are all valid",
    "frame_pair": "pair mode: every valid projectile clip at g = 15 (highest in-range g), scene seed 0",
})


def curve_label(ax, x, y, k, text, **kw):
    """on_line along a curve: the label follows the local direction at index k."""
    on_line(ax, x[k - 1], y[k - 1], x[k + 1], y[k + 1], text, frac=0.5, **kw)


def fig_frame(manifest):
    """Frame-implied channel. (a) real clips of the model whose in-range slope is largest, given frames (blue),
    generated continuation (crimson), the simulator's own 1 s path (dashed); (b) median g_hat vs g, frame vs text
    channel; (c, d) pair mode: tracked height between the two key frames vs the true motion and constant-speed
    motion, each labelled on its line; (e) the scene's first second only (exploratory)."""
    import v2_figure_options as FO
    from matplotlib.lines import Line2D
    sys.path.insert(0, os.path.join(CODE_DIR, "experiments"))
    from physweep_metrics import faithfulness_slope
    from v2_frame_analysis import pair_references

    per = {m: [r for r in records(m, FRAME_RUN) if r["system"] == "projectile" and "error" not in r]
           for m in FRAME_MODELS}
    txt = {m: [r for r in records(m) if r["system"] == "projectile"] for m in FRAME_MODELS}

    def beta(rs):
        v = [r for r in rs if is_valid(r) and r["split"] == "in"]
        return faithfulness_slope([r["theta"] for r in v], [r["theta_hat"] for r in v]) if len(v) >= 3 else -np.inf

    best = max(FRAME_MODELS, key=lambda m: beta(per[m]))
    ok = {(r["scene_seed"], r["noise_seed"], r["theta"]): r for r in per[best] if is_valid(r)}
    gs = (1.6, 9.8, 25)
    seeds = next((s, z) for s in range(4) for z in range(1000, 1004) if all((s, z, g) in ok for g in gs))
    out = dict(model=best, beta_in=float(beta(per[best])), scene_seed=seeds[0], noise_seed=seeds[1], clips=[])

    FH = 4.2
    fig = plt.figure(figsize=(FULL_W, FH))
    L, W, GAP, IMTOP = 0.012, 0.168, 0.006, 0.89
    H = W * FULL_W / FH
    for i, g in enumerate(gs):
        r = ok[(seeds[0], seeds[1], g)]
        ax = fig.add_axes([L + i * (W + GAP), IMTOP - H, W, H])
        fr = frames_rgb(r, FRAME_RUN)
        a, b = fitted_window(r)
        idx = np.unique(np.linspace(0, b - 1, 8).round().astype(int))
        show(ax, faded_strobe(fr, idx))
        _, sx, sy, _ = FO.sim("projectile", g, seed=seeds[0])
        ax.plot(sx, sy, color=INK, ls=(0, (2, 1.6)), lw=0.7)
        cx, cy = track(r, "blob_cx"), track(r, "blob_cy")
        ax.plot(cx[:a + 1], cy[:a + 1], color=BLUE, lw=1.3)
        ax.plot(cx[a:b], cy[a:b], color=ACCENT, lw=1.0)
        badge(ax, f"{a} given frames", "tl", fs=5.6, fc=BLUE, alpha=0.9)
        badge(ax, f"$\\hat g$ = {num(r['theta_hat'])}", "br", fc=GOLD, fs=6.3, alpha=0.95)
        under(ax, f"requested $g$ = {g:g} m s$^{{-2}}$", fs=7, dy=-0.03)
        out["clips"].append(dict(clip_id=r["clip_id"], theta=g, theta_hat=r["theta_hat"], r2=r["r2"],
                                 n_given=a, fit_end=b, frames_shown=idx.tolist()))
    letter(fig, L, IMTOP + 0.025, "a", f"{label_name(best)}, frame channel, scene seed {seeds[0]}, "
                                        f"noise seed {seeds[1]}")
    fig.legend([Line2D([], [], color=BLUE, lw=1.3), Line2D([], [], color=ACCENT, lw=1.0),
                Line2D([], [], color=INK, ls=(0, (2, 1.6)), lw=0.7)],
               ["given frames", "generated", "simulator, 1 s"], loc="upper left",
               bbox_to_anchor=(L, IMTOP - H - 0.075), ncol=3, fontsize=6.3, handlelength=2.0, columnspacing=1.4,
               borderaxespad=0)

    grid = sorted({r["theta"] for m in per for r in per[m]})
    ax = fig.add_axes([0.59, IMTOP - H, 0.2, H])
    in_range_band(ax)
    ax.plot([0, 26], [0, 26], color=INK, ls=(0, (4, 2.5)), lw=0.8, zorder=1)
    out["medians_frame"], out["medians_text"] = {}, {}
    for m in FRAME_MODELS:
        mf, mt = medians(per[m], grid), medians(txt[m], grid)
        out["medians_frame"][m] = dict(zip(map(str, grid), [None if not np.isfinite(x) else float(x) for x in mf]))
        out["medians_text"][m] = dict(zip(map(str, grid), [None if not np.isfinite(x) else float(x) for x in mt]))
        ax.plot(grid, mt, **dict(mkw(m, ms=2.4, lw=0.7, hollow=True), ls=(0, (1, 1.3))))
        ax.plot(grid, mf, **mkw(m, ms=3.0, lw=1.0))
    ax.set_xlim(0, 26), ax.set_ylim(-6, 26)
    ax.set_xlabel("requested $g$ (m s$^{-2}$)", labelpad=1.5)
    ax.set_ylabel("median recovered $\\hat g$", labelpad=1.5)
    on_line(ax, 0, 0, 26, 26, "physics, $\\hat g = g$", frac=0.68)
    letter(ax, -0.3, 1.06, "b", "Frame vs text channel, valid clips")
    hs, ls_ = model_handles(FRAME_MODELS)
    ls_ = [f"{n} ({FRAME_MODE[m]})" for m, n in zip(FRAME_MODELS, ls_)]
    hs += [Line2D([], [], color="0.3", lw=1.0, marker="o", ms=3.0, mfc="0.3", mec="0.3"),
           Line2D([], [], color="0.3", lw=0.7, ls=(0, (1, 1.3)), marker="o", ms=2.4, mfc="white", mec="0.3")]
    ls_ += ["frame channel", "text channel"]
    fig.legend(hs, ls_, loc="center left", bbox_to_anchor=(0.8, IMTOP - H / 2), fontsize=6.2,
               handletextpad=0.3, labelspacing=0.5, borderaxespad=0, handlelength=1.8)

    BOT, BH, BW, BX = 0.09, 0.32, 0.25, (0.07, 0.395, 0.725)
    out["pair"] = {}
    for j, m in enumerate(("dynamicrafter", "wan22_i2v_a14b")):
        ax = fig.add_axes([BX[j], BOT, BW, BH])
        rs = [r for r in per[m] if is_valid(r) and r["theta"] == 15 and r["scene_seed"] == 0]
        out["pair"][m] = []
        for r in sorted(rs, key=lambda r: r["noise_seed"]):
            cx, cy = track(r, "blob_cx"), track(r, "blob_cy")
            t = np.arange(len(cy)) * r["dt"]
            (px, py), (lx, ly) = pair_references(r)
            g0 = r["ground_row0"]
            ax.plot(t, fit_coordinate("projectile", cx, cy, g0), color=MSTYLE[m][0], lw=0.8, alpha=0.75)
            out["pair"][m].append(dict(clip_id=r["clip_id"], theta_hat=r["theta_hat"], noise_seed=r["noise_seed"]))
        if rs:
            hp, hl = fit_coordinate("projectile", px, py, g0), fit_coordinate("projectile", lx, ly, g0)
            ax.plot(t, hp, color=INK, lw=1.2)
            ax.plot(t, hl, color=INK, lw=1.0, ls=(0, (4, 2.5)))
            ax.plot([t[0], t[-1]], [hl[0], hl[-1]], "o", ms=3.4, mfc="white", mec=INK, mew=0.9, zorder=5)
            ax.autoscale_view()
            ax.set_xlim(ax.get_xlim()), ax.set_ylim(ax.get_ylim())       # fix limits so labels follow the lines
            k = int(len(t) * 0.2)
            curve_label(ax, t, hp, k, "physics", color=INK, fs=6.4)
            on_line(ax, t[0], hl[0], t[-1], hl[-1], "constant speed", frac=0.66, color=INK, fs=6.4, dy=-24)
            ax.plot(0.66, 0.08, "o", ms=3.4, mfc="white", mec=INK, mew=0.9, transform=ax.transAxes)
            ax.text(0.69, 0.08, "key frames", transform=ax.transAxes, ha="left", va="center", fontsize=6,
                    color="0.3", fontstyle="italic")
        ax.set_xlabel("time (s)", labelpad=1.5), ax.set_ylabel("height (px)", labelpad=1.5)
        letter(ax, -0.2, 1.05, "cd"[j], f"{label_name(m)}, pair mode, $g$ = 15, {len(rs)} clips")

    ax = fig.add_axes([BX[2], BOT, BW, BH])
    path = os.path.join(REV, "results_v2", "window_sensitivity_clips.jsonl")
    wc = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    wc = [c for c in wc if c.get("run") == FRAME_RUN and c["system"] == "projectile"]
    in_range_band(ax)
    ax.plot([0, 26], [0, 26], color=INK, ls=(0, (4, 2.5)), lw=0.8, zorder=1)
    out["medians_window"] = {}
    for m in FRAME_MODELS:
        mw = medians([c for c in wc if c["model"] == m], grid)
        out["medians_window"][m] = dict(zip(map(str, grid), [None if not np.isfinite(x) else float(x) for x in mw]))
        ax.plot(grid, mw, **mkw(m, ms=3.0, lw=1.0))
    ax.set_xlim(0, 26), ax.set_ylim(-6, 26)
    ax.set_xlabel("requested $g$ (m s$^{-2}$)", labelpad=1.5)
    ax.set_ylabel("median recovered $\\hat g$", labelpad=1.5)
    on_line(ax, 0, 0, 26, 26, "physics", frac=0.82)
    letter(ax, -0.2, 1.05, "e", "First second only (exploratory)")
    save(fig, "frame")
    manifest["frame"] = out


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


def fig_photo(manifest):
    """(a) The conditioning frame of each photographed room, as the analysis sees it; (b) three valid clips of one
    model, text channel, same seeds; (c) median g_hat vs g on the photo scenes."""
    from matplotlib.lines import Line2D
    from physweep import photo, render as Rr
    from physweep.conditioning import PROJECTILE_CLEARANCE_PX
    FH = 3.35
    fig = plt.figure(figsize=(FULL_W, FH))
    L, W1, G1 = 0.012, 0.133, 0.006
    H1 = W1 * FULL_W / FH
    T1 = 0.925
    out = dict(rooms=photo.load_cfg()["rooms"])
    for s_ in range(4):                                  # (a) the conditioning frame of each room, g = 9.8
        master = Rr.simulate_projectile(g=9.8, seed=s_, ground_clearance_px=PROJECTILE_CLEARANCE_PX, style="photo")[0]
        ax = fig.add_axes([L + s_ * (W1 + G1), T1 - H1, W1, H1])
        show(ax, photo.analysis_square(master[:1])[0])
        under(ax, f"room {s_}", fs=6.8, dy=-0.025)
    letter(fig, L, T1 + 0.018, "a", "Conditioning frame of each room, as the analysis sees it")

    m, run = "wan22_i2v_a14b", "photo_text"
    ok = {(r["scene_seed"], r["noise_seed"], r["theta"]): r for r in records(m, run)
          if r["system"] == "projectile" and is_valid(r)}
    gs = (1.6, 9.8, 25)
    seeds = next((s_, z) for s_ in range(4) for z in range(1000, 1004) if all((s_, z, g) in ok for g in gs))
    out.update(model=m, run=run, scene_seed=seeds[0], noise_seed=seeds[1], clips=[])
    W2 = (4 * W1 + 3 * G1 - 2 * 0.008) / 3
    H2 = W2 * FULL_W / FH
    T2 = T1 - H1 - 0.135
    for i, g in enumerate(gs):                           # (b) three valid clips, same seeds
        r = ok[(seeds[0], seeds[1], g)]
        ax = fig.add_axes([L + i * (W2 + 0.008), T2 - H2, W2, H2])
        fr = frames_rgb(r, run=run)
        a, b = fitted_window(r)
        idx = np.unique(np.linspace(a, b - 1, 8).round().astype(int))
        show(ax, faded_strobe(fr, idx))
        cx, cy = track(r, "blob_cx"), track(r, "blob_cy")
        ax.plot(cx[a:b], cy[a:b], color=ACCENT, lw=1.0)
        badge(ax, f"$\\hat g$ = {num(r['theta_hat'])}", "br", fc=GOLD, fs=6.3, alpha=0.95)
        under(ax, f"requested $g$ = {g:g} m s$^{{-2}}$", fs=7, dy=-0.025)
        out["clips"].append(dict(clip_id=r["clip_id"], theta=g, theta_hat=r["theta_hat"], frames_shown=idx.tolist()))
    letter(fig, L, T2 + 0.018, "b", f"{label_name(m)}, text channel, room {seeds[0]}, noise seed {seeds[1]}")

    ax = fig.add_axes([0.655, 0.15, 0.185, 0.73])        # (c) medians, valid clips
    grid = [1.6, 5, 7, 9.8, 12, 15, 25]
    in_range_band(ax)
    ax.plot([0, 26], [0, 26], color=INK, ls=(0, (4, 2.5)), lw=0.8, zorder=1)
    series = [("dynamicrafter", "photo_text"), ("wan22_i2v_a14b", "photo_text"), ("ltx2", "photo_text"),
              ("cosmos2_2b", "photo_text"), ("ltx2", "photo_frame")]
    out["medians"], hs, labs, allv = {}, [], [], []
    for mm, rr in series:
        rs = [r for r in records(mm, rr) if r["system"] == "projectile" and is_valid(r)]
        med = medians(rs, grid)
        out["medians"][f"{rr}/{mm}"] = [None if not np.isfinite(x) else float(x) for x in med]
        allv += [x for x in med if np.isfinite(x)]
        if rr == "photo_frame":
            kw = dict(mkw(mm, ms=3.4, lw=1.6), mfc="white")
            lab = f"{label_name(mm)}, frame channel"
        elif mm == "cosmos2_2b":
            kw = dict(mkw(mm, ms=3.0, lw=0.8, hollow=True), ls=(0, (1, 1.3)))
            lab = f"{label_name(mm)}*"
        else:
            kw = mkw(mm, ms=3.0, lw=0.9)
            lab = label_name(mm)
        ax.plot(grid, med, **kw)
        hs.append(Line2D([], [], **kw)), labs.append(lab)
    ax.set_xlim(0, 26), ax.set_ylim(min(-4, min(allv) - 1), max(26, max(allv) + 2))
    ax.set_xlabel("requested $g$ (m s$^{-2}$)", labelpad=1.5)
    ax.set_ylabel("median recovered $\\hat g$", labelpad=1.5)
    on_line(ax, 0, 0, 26, 26, "physics, $\\hat g = g$", frac=0.87)
    letter(ax, -0.32, 1.035, "c", "Photo scenes, valid clips")
    fig.legend(hs, labs, loc="center left", bbox_to_anchor=(0.85, 0.52), fontsize=6.2, handletextpad=0.3,
               labelspacing=0.55, borderaxespad=0, handlelength=2.0)
    fig.text(0.85, 0.2, "text channel unless marked\n* fewer than 25% of\n  clips valid", fontsize=5.8, color="0.35",
             fontstyle="italic", va="top", linespacing=1.2)
    save(fig, "photo")
    manifest["photo"] = out


def fig_pipeline(manifest):
    """Figure 2: the pipeline as four numbered panels (after PhysResponse, Fig. 3), with real images: the request
    and its two channels, the nine generators and the two seeds, tracking and the validity checks of Section 4.5
    in order, the fit and the per-sweep quantities. The clip is the teaser's g = 1.6 clip."""
    import v2_figure_options as FO
    from matplotlib.patches import FancyBboxPatch
    from physweep.prompts import gravity_prompt
    PUR = "#5b3c9e"
    fig = plt.figure(figsize=(FULL_W, 2.5))
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, 1), bg.set_ylim(0, 1), bg.axis("off")
    xs = [0.004, 0.256, 0.502, 0.751]
    ws = [0.246, 0.240, 0.243, 0.245]
    heads = ["Request and render", "Generate", "Track and check", "Fit and attribute"]
    for i, (x, w, h) in enumerate(zip(xs, ws, heads)):
        bg.add_patch(FancyBboxPatch((x, 0.02), w, 0.955, boxstyle="round,pad=0,rounding_size=0.018",
                                    fc="#fbfbfd", ec="0.72", lw=0.7, transform=bg.transAxes))
        bg.text(x + 0.01, 0.905, str(i + 1), fontsize=15, fontweight="bold", color=PUR, va="center")
        bg.plot([x + 0.032, x + 0.032], [0.86, 0.95], color="0.75", lw=0.7)
        bg.text(x + 0.04, 0.905, h, fontsize=8.5, fontweight="bold", va="center")
        bg.plot([x + 0.01, x + w - 0.01], [0.84, 0.84], color="0.8", lw=0.6)
    for x in xs[1:]:
        FO.arrow(bg, (x - 0.011, 0.5), (x + 0.003, 0.5), color="0.35")
    ok = {(x["scene_seed"], x["noise_seed"], x["theta"]): x for x in records("wan22_i2v_a14b") if is_valid(x)}
    r = ok[(0, 1000, 1.6)]
    f = FO.frames(r); a, b = FO.window(r)

    # 1 request and render
    x = xs[0]
    bg.text(x + 0.012, 0.77, "known parameter", fontsize=6.3, color="0.35", va="top", fontstyle="italic")
    bg.text(x + 0.012, 0.715, "$g$ = 1.6", fontsize=15, color=PUR, va="top", fontweight="bold")
    bg.text(x + 0.012, 0.6, "m s$^{-2}$, of 7 values\n1.6 to 25", fontsize=6.3, va="top", color="0.25")
    fr0, _, _, _ = FO.sim("projectile", 1.6, seed=0)
    ax = fig.add_axes([x + 0.125, 0.47, 0.11, 0.11 * FULL_W / 2.5]); show(ax, fr0[0])
    badge(ax, "scene seed $s$", "tr", fs=5.5)
    under(ax, "first frame (start state)", fs=6, dy=-0.02)
    bg.add_patch(FancyBboxPatch((x + 0.008, 0.045), 0.111, 0.33, boxstyle="round,pad=0,rounding_size=0.012",
                                fc="white", ec=PUR, lw=0.6, ls=(0, (2, 1.5))))
    bg.text(x + 0.0635, 0.35, "text channel", fontsize=6.5, ha="center", va="top", fontweight="bold", color=PUR)
    pr = gravity_prompt(1.6)
    k = pr.index("with acceleration")
    bg.text(x + 0.0635, 0.29, "\u201c\u2026 falling on a plain\nbackground with\nacceleration", fontsize=5.6,
            ha="center", va="top", fontstyle="italic", linespacing=1.15)
    bg.text(x + 0.0635, 0.155, "1.6 meters per\nsecond squared \u2026\u201d", fontsize=5.6, ha="center", va="top",
            fontstyle="italic", color=PUR, fontweight="bold", linespacing=1.15)
    bg.add_patch(FancyBboxPatch((x + 0.126, 0.045), 0.111, 0.33, boxstyle="round,pad=0,rounding_size=0.012",
                                fc="white", ec=BLUE, lw=0.6, ls=(0, (2, 1.5))))
    bg.text(x + 0.1815, 0.35, "frame channel", fontsize=6.5, ha="center", va="top", fontweight="bold", color=BLUE)
    frs, cxs, cys, _ = FO.sim("projectile", 1.6, seed=0)
    ax = fig.add_axes([x + 0.133, 0.105, 0.097, 0.097 * FULL_W / 2.5])
    show(ax, faded_strobe(frs, np.arange(0, 9)))
    ax.plot(cxs[:9], cys[:9], color=BLUE, lw=0.9)
    c0, c1 = np.nanmean(cxs[:9]), np.nanmean(cys[:9])
    ax.set_xlim(c0 - 45, c0 + 45), ax.set_ylim(c1 + 45, c1 - 45)
    under(ax, "given frames imply $g$", fs=5.6, dy=-0.02)

    # 2 generate
    x = xs[1]
    bg.text(x + 0.012, 0.79, "9", fontsize=22, color=PUR, va="top", fontweight="bold")
    bg.text(x + 0.05, 0.775, "frozen open image-to-\nvideo generators", fontsize=6.6, va="top", linespacing=1.15)
    for j, m in enumerate(MODEL_NAMES):
        bg.text(x + 0.014 + (j % 2) * 0.112, 0.655 - (j // 2) * 0.047, MODEL_NAMES[m], fontsize=5.6,
                color=MSTYLE[m][0], fontweight="bold", va="top")
    ax = fig.add_axes([x + 0.012, 0.035, 0.1, 0.1 * FULL_W / 2.5]); show(ax, faded_strobe(f, np.unique(
        np.linspace(a, b - 1, 8).round().astype(int))))
    badge(ax, "noise seed $z$", "tr", fs=5.5)
    bg.text(x + 0.122, 0.27, "same request and\nscene, another\nnoise seed:\nanother clip", fontsize=6.2,
            va="top", linespacing=1.2, color="0.2")
    bg.text(x + 0.122, 0.085, "Wan2.2-I2V-A14B,\n$g$ = 1.6, $s$ = 0", fontsize=5.6, va="top", color="0.4",
            fontstyle="italic", linespacing=1.15)

    # 3 track and check
    x = xs[2]
    ax = fig.add_axes([x + 0.012, 0.47, 0.11, 0.11 * FULL_W / 2.5])
    show(ax, faded_strobe(f, np.unique(np.linspace(a, b - 1, 8).round().astype(int))))
    ax.plot(track(r, "blob_cx")[a:b], track(r, "blob_cy")[a:b], color=ACCENT, lw=0.9)
    under(ax, "ball centroid track", fs=6, dy=-0.02)
    an = json.load(open(os.path.join(REV, "results_v2", "main_text_analysis.json")))["results"]
    n_all, n_ok = sum(v["n_clips"] for v in an.values()), sum(v["n_valid"] for v in an.values())
    bg.text(x + 0.13, 0.775, f"{n_ok:,}", fontsize=15, color=PUR, va="top", fontweight="bold")
    bg.text(x + 0.13, 0.66, f"valid of {n_all:,} text-\nchannel clips ({100 * n_ok / n_all:.0f}%)", fontsize=6.2,
            va="top", linespacing=1.15)
    bg.text(x + 0.13, 0.555, "second tracker:\nCoTracker3", fontsize=5.8, va="top", color="0.4", fontstyle="italic",
            linespacing=1.15)
    checks = ["fit $R^2 \\geq$ 0.8, ball found in every frame", "floor line moves at most 3 px",
              "one object in 90% of frames", "size within 0.5 to 2 times", "ball moves (bouncing ball)"]
    bg.text(x + 0.012, 0.36, "validity checks, in order", fontsize=6.3, fontweight="bold", va="top")
    for j, c in enumerate(checks):
        bg.text(x + 0.016, 0.3 - j * 0.052, "\u2713", fontsize=6.5, color="#2e7d32", va="top", fontweight="bold",
                family="DejaVu Sans")
        bg.text(x + 0.034, 0.297 - j * 0.052, c, fontsize=6.1, va="top")

    # 4 fit and attribute
    x = xs[3]
    axp = fig.add_axes([x + 0.03, 0.47, 0.1, 0.33])
    t, h = FO.height(r)
    axp.plot(t, h, "o", ms=2.0, color=ACCENT, mec="none")
    co = np.polyfit(t, h, 2)
    tt = np.linspace(t[0], t[-1], 100)
    axp.plot(tt, np.polyval(co, tt), color=GOLD, lw=1.1)
    axp.set_xticks([]), axp.set_yticks([])
    axp.set_xlabel("time", fontsize=6, labelpad=1), axp.set_ylabel("height", fontsize=6, labelpad=1)
    bg.text(x + 0.14, 0.775, "parabola before\nfloor contact", fontsize=6.2, va="top", linespacing=1.15)
    bg.text(x + 0.14, 0.66, f"$\\hat g$ = {num(r['theta_hat'])}", fontsize=10, color=GOLD, va="top", fontweight="bold")
    bg.text(x + 0.14, 0.575, "requested 1.6", fontsize=6.4, color=PUR, va="top", fontstyle="italic")
    bg.text(x + 0.012, 0.36, "over the sweep", fontsize=6.3, fontweight="bold", va="top")
    bg.text(x + 0.012, 0.3, "slope $\\beta$ of $\\hat\\theta$ on $\\theta$, rank $\\rho$, error PRE", fontsize=6.1,
            va="top")
    sh = an["wan22_i2v_a14b/projectile"]["decomposition"]["corrected"]
    bg.text(x + 0.012, 0.235, "chance-corrected variance shares,\nthis model, projectile", fontsize=6.1, va="top",
            linespacing=1.1)
    axb = fig.add_axes([x + 0.07, 0.04, 0.15, 0.115])
    names = ["request", "scene seed", "noise seed"]
    vals = [sh["request"], sh["scene"], sh["noise"]]
    axb.barh(range(3), vals, color=[PUR, "0.55", ACCENT], height=0.62)
    for j, v in enumerate(vals):
        axb.text(v + 0.006, j, f"{v:.2f}", va="center", fontsize=5.8)
    axb.set_yticks(range(3)), axb.set_yticklabels(names, fontsize=5.8), axb.invert_yaxis()
    axb.set_xlim(0, 0.25), axb.set_xticks([])
    for sp in ("top", "right", "bottom"):
        axb.spines[sp].set_visible(False)
    axb.tick_params(length=0, pad=1.5)
    save(fig, "pipeline")
    manifest["pipeline"] = dict(model="wan22_i2v_a14b", run="main_text", clip_id=r["clip_id"], theta=1.6,
                                theta_hat=r["theta_hat"], scene_seed=0, noise_seed=1000, frames_shown=[int(a), int(b)],
                                n_clips_text=n_all, n_valid_text=n_ok,
                                shares_corrected_wan_projectile={k: float(v) for k, v in sh.items()})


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
