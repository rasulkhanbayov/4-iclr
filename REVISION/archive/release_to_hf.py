#!/usr/bin/env python3
"""
Build the PUBLIC PhysWeep dataset release (plan step 9) and, only when asked, upload it.

  python archive/release_to_hf.py                    # build staging + card + manifest, print the plan; uploads nothing
  python archive/release_to_hf.py --refresh-card     # after editing release_card.md: rewrite README.md only
  python archive/release_to_hf.py --upload --reuse-staging   # create the dataset repo PRIVATE and upload the staging
  python archive/release_to_hf.py --check            # compare the files on HF with the local manifest (no download)
  python archive/release_to_hf.py --publish          # make the repo public (only after you have looked at it on HF)

What goes in (see release_card.md for the reader's view):
  runs/<run>/<model>/clips.jsonl              per-clip record (= clips_rescored.jsonl): request, seeds, prompt,
                                              both trackers' tracks and fits, validity checks and label
  runs/<run>/<model>/plausibility_*.jsonl     rater scores, where a run has them
  runs/<run>/<model>/videos/<clip_id>.mp4     the generated clip, except for models in --hold-videos
  results/                                    REVISION/results_v2 analysis outputs (no step reports, no dry runs)
  code/                                       REVISION/code (no preview3, no caches)
  env/                                        pip lock files, pinned model revisions, weight hashes, DynamiCrafter patch
  assets/photo/                               the eight CC0 textures of the photographed rooms
  README.md, MANIFEST.sha256

The six runs are the ones the paper reports (5,992 clips). Pilots are not released. Videos of HunyuanVideo-1.5
and LTX-2 are held back by default until their licence questions are settled (see release_card.md); their
records are included. Staging is a folder of symlinks (no copies) plus the generated README and manifest.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archive_lib import BASE, REV, hf_token, sha256  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(BASE, "runs")
REPO_ID = os.environ.get("PHYSWEEP_HF_RELEASE", "rasulkhanbayov/physweep")
MARKER = ".physweep_release_staging"

RUNS = {  # run -> what it is (wording follows paper_ivc/main.tex)
    "main_text": "text channel, structured scenes, crossed request x scene seed x noise seed design",
    "api_text": "seed-free tier: text channel, every clip draws a fresh noise seed, as with a commercial service",
    "shaded_text": "text channel, shaded scene style (ablation), paired with the structured clips",
    "main_frame": "frame channel: a second key frame (pair mode) or a prefix of the rendered motion",
    "photo_text": "text channel, projectile scenes built from photographs of rooms",
    "photo_frame": "frame channel (prefix), projectile scenes built from photographs of rooms",
}
MODELS = {  # id -> name in the paper
    "ltx": "LTX-Video", "ltx2": "LTX-2", "cogvideox": "CogVideoX-5B", "cogvideox15_i2v": "CogVideoX1.5-5B",
    "dynamicrafter": "DynamiCrafter", "wan22_ti2v_5b": "Wan2.2-TI2V-5B", "wan22_i2v_a14b": "Wan2.2-I2V-A14B",
    "hunyuan15_i2v": "HunyuanVideo-1.5", "cosmos2_2b": "Cosmos-Predict2-2B",
}
HOLD_DEFAULT = ["hunyuan15_i2v", "ltx2"]
HOLD_REASON = {  # why each held model's videos are left out (shown on the card)
    "hunyuan15_i2v": "its licence does not cover the EU, the UK or South Korea and forbids showing its outputs there",
    "ltx2": "withheld as a precaution regarding its licence terms",
}
RESULTS_SKIP_DIRS = {"dryruns"}
RESULTS_SKIP_FILES = lambda f: f.startswith("STEP") or f == "PHOTO_CHECK.md"  # internal notes, cluster paths
CODE_SKIP_DIRS = {"preview3", "__pycache__", ".cache"}
ENV_FILES = lambda f: f.endswith((".pip-freeze.txt", ".python-version.txt")) or f in (
    "hf_snapshots.json", "weights_sha256.txt")
# Released code must not carry the cluster's default paths (they name the account). These two defaults are
# rewritten in the staged copy only, to the release layout (runs/ and assets/photo/ next to code/).
CODE_SUBST = {
    "experiments/reproduce_numbers.py": [(
        '"/export/hbku-research/rakh90100/physweep_revision/runs"', 'os.path.join(CODE_DIR, "..", "runs")')],
    "physweep/photo.py": [(
        '"/export/hbku-research/rakh90100/physweep_revision"',
        'os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")')],
}
PRIVATE_STRINGS = [b"rakh90100", b"/export/", b"hakurban", b"@iu.edu", b"HF_TOKEN=", b"hf_"]
SCAN_SKIP_EXT = (".mp4", ".jpg", ".png", ".pdf", ".npz", ".npy")
FIELD_DOC = {  # clips.jsonl keys; anything not listed here is reported by the build and documented as "see code"
    "clip_id": "clip identifier (also the video file name)",
    "model": "generator id (table above)",
    "system": "projectile, bouncing_ball or inclined_slide",
    "theta": "requested parameter: g in m/s^2 (projectile), restitution e (ball), friction mu (slide)",
    "split": "in: inside the in-range grid; out: outside it",
    "scene_seed": "renderer seed (scene: ball position and size)",
    "noise_seed": "generator sampling seed",
    "style": "scene style: structured, shaded or photo",
    "channel": "text (value named in the prompt) or frame (value implied by conditioning frames)",
    "mode": "design cell / frame-channel mode (see code/experiments/v2_run.py)",
    "prompt_variant": "prompt template variant",
    "prompt": "the exact prompt given to the generator",
    "video": "path of the clip relative to this folder",
    "fps": "generator frame rate; text-channel fits use dt = 1/fps",
    "dt": "frame channel: frame interval (s) the fit uses (pair mode: key-frame gap / (frames - 1); prefix: 1/fps)",
    "frame_mode": "frame channel: pair (first frame + a second key frame) or prefix (the first k rendered frames)",
    "key_times": "frame channel: scene time (s) of each conditioning frame",
    "n_given": "frame channel: leading output frames that copy the input (prefix mode); they are not fitted",
    "key_frame_err_px": "frame channel: ball-position error (analysis pixels) between the output and each "
                        "conditioning frame it should reproduce",
    "n_frames_out": "frames the generator returned",
    "out_hw": "generator output height and width",
    "n_frames": "frames analysed",
    "gen_seconds": "generation time of the clip",
    "peak_vram_gb": "peak GPU memory of the job",
    "theta_hat": "parameter recovered from the blob-tracker track (closed-form fit)",
    "r2": "R^2 of that fit",
    "blob_cx": "blob tracker: ball centroid x per frame (analysis pixels, 256 x 256)",
    "blob_cy": "blob tracker: ball centroid y per frame",
    "cot_theta_hat": "parameter recovered from the CoTracker3 track",
    "cot_r2": "R^2 of that fit",
    "cot_cx": "CoTracker3 track x per frame",
    "cot_cy": "CoTracker3 track y per frame",
    "label": "validity label: valid, invalid_fit, invalid_camera, invalid_shape or invalid_static (first check failed)",
    "second_tracker": "valid clips only: confirmed (trackers agree), disagree, or unconfirmed (no CoTracker3 estimate)",
    "fit_ok": "fit check passed", "camera_ok": "camera check passed", "single_object_ok": "single-object check passed",
    "stable_size_ok": "stable-size check passed", "static": "ball never moves (static check failed)",
    "shape_fail_reasons": "which shape checks failed",
    "ground_row0": "floor row in frame 0", "ground_row_shift": "largest shift of the floor row (camera check)",
    "area0": "ball area in frame 0 (pixels)", "single_object_frac": "fraction of frames with exactly one object",
    "stable_size_frac": "fraction of frames with stable ball area", "max_components": "most objects in one frame",
    "max_area_ratio": "largest ball area / frame-0 area", "min_area_ratio": "smallest ball area / frame-0 area",
    "max_displacement_px": "largest ball displacement from frame 0 (static check)",
    "original_theta_hat": "theta_hat before re-scoring with the final validity layer",
    "original_label": "label before re-scoring",
}


def files_under(d, skip_dirs=(), keep=lambda f: True):
    out = []
    for r, dirs, fs in os.walk(d):
        dirs[:] = sorted(x for x in dirs if x not in skip_dirs)
        for f in sorted(fs):
            if keep(f) and not f.endswith(".pyc"):
                out.append(os.path.join(r, f))
    return out


def plan(hold):
    """(repo path, local path) for every file, plus per-run/model counts for the card."""
    files, stats = [], []
    for run in RUNS:
        for model in sorted(os.listdir(os.path.join(RUNS_DIR, run))):
            mdir = os.path.join(RUNS_DIR, run, model)
            if not os.path.isdir(mdir):
                continue
            rec = os.path.join(mdir, "clips_rescored.jsonl")
            if not os.path.exists(rec):
                sys.exit(f"missing {rec}")
            rows = [json.loads(x) for x in open(rec) if x.strip()]
            files.append((f"runs/{run}/{model}/clips.jsonl", rec))
            for f in sorted(os.listdir(mdir)):
                if f.startswith("plausibility_") and f.endswith(".jsonl"):
                    files.append((f"runs/{run}/{model}/{f}", os.path.join(mdir, f)))
            vids = []
            if model not in hold:
                vdir = os.path.join(mdir, "videos")
                vids = sorted(f for f in os.listdir(vdir) if f.endswith(".mp4")) if os.path.isdir(vdir) else []
                files += [(f"runs/{run}/{model}/videos/{v}", os.path.join(vdir, v)) for v in vids]
            stats.append(dict(run=run, model=model, clips=len(rows), videos=len(vids),
                              valid=sum(r.get("label") == "valid" for r in rows),
                              keys=sorted({k for r in rows for k in r})))
    res = os.path.join(REV, "results_v2")
    for p in files_under(res, RESULTS_SKIP_DIRS, lambda f: not RESULTS_SKIP_FILES(f)):
        files.append((f"results/{os.path.relpath(p, res)}", p))
    code = os.path.join(REV, "code")
    for p in files_under(code, CODE_SKIP_DIRS):
        files.append((f"code/{os.path.relpath(p, code)}", p))
    env = os.path.join(REV, "env")
    for p in files_under(env, (), lambda f: True):
        rel = os.path.relpath(p, env)
        if ENV_FILES(os.path.basename(p)) or rel.startswith("dynamicrafter" + os.sep):
            files.append((f"env/{rel}", p))
    assets = os.environ.get("PHYSWEEP_ASSETS", os.path.join(BASE, "assets", "photo"))
    for p in files_under(assets, (), lambda f: f.endswith(".jpg")):
        files.append((f"assets/photo/{os.path.basename(p)}", p))
    return files, stats


def size_category(n):
    for lo, hi, name in [(1e3, 1e4, "1K<n<10K"), (1e4, 1e5, "10K<n<100K"), (1e2, 1e3, "100<n<1K")]:
        if lo <= n < hi:
            return name
    return "n<1K" if n < 1e3 else "100K<n<1M"


def card(stats, files, hold):
    by_run = collections.defaultdict(list)
    for s in stats:
        by_run[s["run"]].append(s)
    rows = []
    for run, ss in by_run.items():
        rows.append(f"| `{run}` | {RUNS[run]} | {', '.join(MODELS.get(s['model'], s['model']) for s in ss)} | "
                    f"{sum(s['clips'] for s in ss):,} | {sum(s['valid'] for s in ss):,} | {sum(s['videos'] for s in ss):,} |")
    n_clips = sum(s["clips"] for s in stats)
    n_valid = sum(s["valid"] for s in stats)
    n_vid = sum(s["videos"] for s in stats)
    vid_gb = sum(os.path.getsize(p) for r, p in files if r.endswith(".mp4")) / 1e9
    held = [m for m in hold if any(s["model"] == m for s in stats)]
    held_txt = ("Videos not included (their records are; see *Generators and their terms*): " + "; ".join(
        f"{MODELS[m]} ({sum(s['clips'] for s in stats if s['model'] == m):,} clips): "
        f"{HOLD_REASON.get(m, 'withheld because of its licence terms')}" for m in held) + "."
        if held else "All videos are included.")
    keys = sorted({k for s in stats for k in s["keys"]})
    fields = "\n".join(f"| `{k}` | {FIELD_DOC.get(k, 'see `code/experiments/v2_run.py` and `v2_rescore.py`')} |"
                       for k in keys)
    t = open(os.path.join(HERE, "release_card.md")).read()
    for k, v in {"SIZE_CATEGORY": size_category(n_clips), "RUN_TABLE": "\n".join(rows), "N_CLIPS": f"{n_clips:,}",
                 "N_VALID": f"{n_valid:,}", "N_VIDEOS": f"{n_vid:,}", "VIDEO_GB": f"{vid_gb:.1f}",
                 "HELD_BACK": held_txt, "FIELDS": fields, "N_MODELS": str(len({s['model'] for s in stats}))}.items():
        t = t.replace("{{" + k + "}}", v)
    left = re.findall(r"\{\{[A-Z_]+\}\}", t)  # (the BibTeX entry's {{PhysWeep}} is not a placeholder)
    assert not left, f"unfilled placeholder(s) in release_card.md: {left}"
    undocumented = [k for k in keys if k not in FIELD_DOC]
    return t, undocumented


def scan_private(staging, files):
    """(repo path, string) for every staged text file that names the account, a cluster path or a token."""
    hits = []
    for repo_path, _ in files:
        if repo_path.endswith(SCAN_SKIP_EXT):
            continue
        data = open(os.path.join(staging, repo_path), "rb").read()
        for s in PRIVATE_STRINGS:
            if s == b"hf_":  # token prefix: only flag hf_ followed by a long run of letters/digits
                if re.search(rb"\bhf_[A-Za-z0-9]{30,}", data):
                    hits.append((repo_path, "hf_<token>"))
            elif s in data:
                hits.append((repo_path, s.decode()))
    return hits


def stage_file(staging, repo_path, local):
    """A symlink to the original, or for CODE_SUBST files a copy with the cluster defaults replaced."""
    dst = os.path.join(staging, repo_path)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    rel = repo_path[len("code/"):] if repo_path.startswith("code/") else None
    if rel in CODE_SUBST:
        src = open(local).read()
        for old, new in CODE_SUBST[rel]:
            assert src.count(old) == 1, f"{rel}: expected one {old}"
            src = src.replace(old, new)
        with open(dst, "w") as f:
            f.write(src)
    else:
        os.symlink(os.path.realpath(local), dst)


def build(staging, hold):
    if os.path.exists(staging):
        if not os.path.exists(os.path.join(staging, MARKER)):
            sys.exit(f"{staging} exists and was not made by this script; choose another --staging")
        shutil.rmtree(staging)
    os.makedirs(staging)
    open(os.path.join(staging, MARKER), "w").close()
    files, stats = plan(hold)
    seen = set()
    for repo_path, local in files:
        assert repo_path not in seen, repo_path
        seen.add(repo_path)
        stage_file(staging, repo_path, local)
    text, undocumented = card(stats, files, hold)
    with open(os.path.join(staging, "README.md"), "w") as f:
        f.write(text)
    files.append(("README.md", os.path.join(staging, "README.md")))
    hits = scan_private(staging, files)
    if hits:
        for p, s in hits[:30]:
            print(f"  private string {s!r} in {p}")
        sys.exit(f"{len(hits)} staged file(s) contain a private string; fix before uploading")
    files = [(repo_path, os.path.join(staging, repo_path)) for repo_path, _ in files]  # hash what is staged
    print(f"hashing {len(files)} files ...", flush=True)
    tmp = os.path.join(staging, "MANIFEST.sha256.partial")
    with open(tmp, "w") as f:
        for repo_path, local in sorted(files):
            f.write(f"{sha256(local)}  {repo_path}\n")
    os.replace(tmp, os.path.join(staging, "MANIFEST.sha256"))
    return files, stats, undocumented


def check(api, repo_id, staging):
    local = {}
    for line in open(os.path.join(staging, "MANIFEST.sha256")):
        p = line.rstrip("\n").split("  ", 1)[1]
        local[p] = os.path.getsize(os.path.join(staging, p))
    local["MANIFEST.sha256"] = os.path.getsize(os.path.join(staging, "MANIFEST.sha256"))
    remote = {x.path: x.size for x in api.list_repo_tree(repo_id, repo_type="dataset", recursive=True)
              if getattr(x, "size", None) is not None}
    missing = sorted(set(local) - set(remote))
    extra = sorted(set(remote) - set(local) - {".gitattributes"})
    wrong = sorted(p for p in set(local) & set(remote) if local[p] != remote[p])
    print(f"local {len(local)} files, on HF {len(remote)}; missing {len(missing)}, extra {len(extra)}, "
          f"size differs {len(wrong)}")
    for name, lst in (("missing", missing), ("extra", extra), ("size differs", wrong)):
        for p in lst[:10]:
            print(f"  {name}: {p}")
    return not (missing or wrong)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging", default=os.path.join(BASE, "hf_release_staging"))
    ap.add_argument("--repo-id", default=REPO_ID)
    ap.add_argument("--hold-videos", nargs="*", default=HOLD_DEFAULT,
                    help=f"models whose videos are left out (default: {' '.join(HOLD_DEFAULT)}); give none to include all")
    ap.add_argument("--reuse-staging", action="store_true", help="resume an interrupted upload with the same staging")
    ap.add_argument("--refresh-card", action="store_true",
                    help="in an existing staging, re-stage and re-hash every file except the videos (after editing the "
                         "card or the code; seconds instead of re-hashing 18 GB)")
    ap.add_argument("--upload", action="store_true", help="create the repo PRIVATE and upload")
    ap.add_argument("--check", action="store_true", help="compare HF with the local manifest")
    ap.add_argument("--publish", action="store_true", help="make the repo public (after checking it on HF)")
    a = ap.parse_args()
    hold = set(a.hold_videos)
    unknown = hold - set(MODELS)
    if unknown:
        sys.exit(f"unknown model id(s): {sorted(unknown)}")

    if a.check or a.publish:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token())
        if a.check:
            ok = check(api, a.repo_id, a.staging)
            print("OK" if ok else "NOT complete: re-run --upload --reuse-staging")
        if a.publish:
            if not check(api, a.repo_id, a.staging):
                sys.exit("not publishing: the upload is incomplete")
            api.update_repo_settings(a.repo_id, repo_type="dataset", private=False)
            print(f"public: https://huggingface.co/datasets/{a.repo_id}")
        return

    if a.refresh_card:
        man = os.path.join(a.staging, "MANIFEST.sha256")
        if not (os.path.exists(os.path.join(a.staging, MARKER)) and os.path.exists(man)):
            sys.exit(f"no finished staging at {a.staging}; run without --refresh-card first")
        files, stats = plan(hold)
        old = {ln.rstrip("\n").split("  ", 1)[1]: ln for ln in open(man)}
        planned = {r for r, _ in files}
        if {r for r in old if r.endswith(".mp4")} != {r for r in planned if r.endswith(".mp4")}:
            sys.exit("the set of videos changed (e.g. --hold-videos); rebuild without --refresh-card")
        small = [(r, p) for r, p in files if not r.endswith(".mp4")]
        gone = [r for r in old if not r.endswith(".mp4") and r != "README.md" and r not in planned]
        for r in gone:
            os.remove(os.path.join(a.staging, r))
        for r, p in small:
            stage_file(a.staging, r, p)
        text, undocumented = card(stats, files, hold)
        readme = os.path.join(a.staging, "README.md")
        with open(readme, "w") as f:
            f.write(text)
        small.append(("README.md", readme))
        hits = scan_private(a.staging, small)
        if hits:
            sys.exit(f"{len(hits)} staged file(s) contain a private string: {hits[:10]}")
        lines = [ln for r, ln in old.items() if r.endswith(".mp4")]
        lines += [f"{sha256(os.path.join(a.staging, r))}  {r}\n" for r, _ in small]
        with open(man + ".partial", "w") as f:
            f.writelines(sorted(lines, key=lambda ln: ln.split("  ", 1)[1]))
        os.replace(man + ".partial", man)
        print(f"re-staged and re-hashed {len(small)} files (all but the {len(lines) - len(small)} videos); "
              f"removed {len(gone)}; record fields documented as 'see code': {', '.join(undocumented) or 'none'}")
        return

    if a.reuse_staging and os.path.exists(os.path.join(a.staging, "MANIFEST.sha256")):
        files = [(p, os.path.join(a.staging, p)) for p in
                 (line.rstrip("\n").split("  ", 1)[1] for line in open(os.path.join(a.staging, "MANIFEST.sha256")))]
        stats, undocumented = [], []
    else:
        files, stats, undocumented = build(a.staging, hold)
    size = collections.Counter()
    count = collections.Counter()
    for repo_path, local in files:
        top = repo_path.split("/")[0] if "/" in repo_path else repo_path
        if repo_path.endswith(".mp4"):
            top = "videos"
        size[top] += os.path.getsize(local)
        count[top] += 1
    print(f"\nstaging: {a.staging}\nrepo:    {a.repo_id} (dataset)")
    for name in sorted(size, key=lambda k: -size[k]):
        print(f"  {name:<12} {count[name]:>6} files  {size[name] / 1e9:8.3f} GB")
    print(f"  {'total':<12} {sum(count.values()):>6} files  {sum(size.values()) / 1e9:8.3f} GB")
    if stats:
        print(f"  clips {sum(s['clips'] for s in stats):,} in {len(stats)} run/model folders; videos held back for: "
              f"{', '.join(sorted(hold)) or 'none'}")
    if undocumented:
        print(f"  record fields documented as 'see code': {', '.join(undocumented)}")
    if not a.upload:
        print(f"\nNothing uploaded. Read {os.path.join(a.staging, 'README.md')}, then re-run with --upload.")
        return
    from huggingface_hub import HfApi
    tok = hf_token()
    if not tok:
        sys.exit("no HF token (set HF_TOKEN or put an HF_TOKEN= line in 4-ICLR/.env)")
    api = HfApi(token=tok)
    api.create_repo(a.repo_id, repo_type="dataset", private=True, exist_ok=True)
    api.upload_large_folder(repo_id=a.repo_id, repo_type="dataset", folder_path=a.staging,
                            ignore_patterns=[MARKER, ".cache/**", "*.partial"], private=True)
    print(f"\nuploaded (private) to https://huggingface.co/datasets/{a.repo_id}\nNext: --check, look at it on HF, then --publish")


if __name__ == "__main__":
    main()
