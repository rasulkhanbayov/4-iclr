---
license: other
license_name: physweep-mixed
pretty_name: PhysWeep
size_categories:
  - {{SIZE_CATEGORY}}
annotations_creators:
  - machine-generated
tags:
  - video-generation
  - image-to-video
  - physics
  - evaluation
  - benchmark
viewer: false
---

# PhysWeep: do image-to-video generators realize a requested physical parameter?

PhysWeep asks an image-to-video generator for a known physical parameter (gravity, restitution or friction),
recovers the parameter from the generated pixels by tracking and a closed-form physical fit, and keeps a
recovery only if the clip passes validity checks for a single, intact object under a fixed camera. This
repository holds the clips, the per-clip measurements and the code behind the paper *PhysWeep: measuring
whether image-to-video generators realize a requested physical parameter* (under review).

**All videos in this dataset are machine-generated** by the image-to-video models listed below, from synthetic
scenes rendered by the PhysWeep code (or built from CC0 texture photographs). There is no real footage and no
data about people.

## Contents

| run | what | generators | clips | valid | videos here |
|---|---|---|---|---|---|
{{RUN_TABLE}}

{{N_CLIPS}} clip records from {{N_MODELS}} generators, {{N_VALID}} of them valid measurements;
{{N_VIDEOS}} videos ({{VIDEO_GB}} GB). {{HELD_BACK}}

## Layout

| path | contents |
|---|---|
| `runs/<run>/<model>/clips.jsonl` | one record per clip (fields below) |
| `runs/<run>/<model>/plausibility_*.jsonl` | vision-language plausibility ratings, where the run has them |
| `runs/<run>/<model>/videos/<clip_id>.mp4` | the generated clip, as the generator returned it |
| `results/` | the analysis outputs the paper's numbers are computed from |
| `code/` | the PhysWeep code: scene renderer, generator wrappers, trackers, validity checks, analysis, tables and figures |
| `env/` | pip lock files, the pinned revision of every model repository (`hf_snapshots.json`), weight hashes, the DynamiCrafter inference patch |
| `assets/photo/` | the texture photographs used for the photographed rooms |
| `MANIFEST.sha256` | sha256 of every file (`sha256sum -c MANIFEST.sha256`) |

The conditioning images are not stored: the renderer regenerates them exactly from `system`, `theta`,
`scene_seed` and `style` (`code/physweep/render.py`, `code/physweep/photo.py`).

## Record fields (`clips.jsonl`)

| field | meaning |
|---|---|
{{FIELDS}}

Tracks are in analysis coordinates: the centre square of each frame, resized to 256 x 256.

## How the clips were made

1. The renderer draws the first frame of a scene (a ball and the physics it needs: floor, slope) from a scene
   seed.
2. The generator receives that frame with a prompt that names the requested value (text channel), or with
   further frames whose motion implies it (frame channel).
3. Two trackers (a blob tracker and CoTracker3) follow the ball; a closed-form fit recovers the parameter.
4. Validity checks label each clip: one object, stable size, fixed camera, visible motion, a fit that
   describes the motion, and agreement of the two trackers. Only `valid` clips count as measurements.

The exact settings of every generator (resolution, frames, steps, guidance) are in the paper's appendix
and in `code/physweep/generators.py`.

## Generators and their terms

The clips inherit the terms of the model that generated them. Checked against each licence at the pinned
revision (`env/hf_snapshots.json`). Use of the clips is limited to research and non-commercial purposes
overall.

| model | licence | conditions on outputs |
|---|---|---|
| LTX-Video 2B v0.9 | RAIL-M (2024-11-22) | research purposes only; disclose as machine-generated; the licence's use restrictions apply |
| LTX-2 | LTX-2 Community License (2026-01-05) | disclose as machine-generated; the licence's use restrictions apply |
| CogVideoX-5B-I2V, CogVideoX1.5-5B-I2V | CogVideoX License | academic use |
| Wan2.2-TI2V-5B, Wan2.2-I2V-A14B | Apache-2.0 | no rights claimed over outputs |
| HunyuanVideo-1.5 | Tencent Hunyuan Community License | not licensed in the EU, the UK or South Korea; outputs may not be used to improve other AI models |
| Cosmos-Predict2-2B Video2World | NVIDIA Open Model License | generated with the guardrail active |
| DynamiCrafter 512 (+ Interp) | model card: research/non-commercial | research and non-commercial use |

## Licence of our parts

- Records, analysis outputs and this card: CC BY-NC 4.0.
- Code (`code/`): MIT, except `env/dynamicrafter/`, which is DynamiCrafter's own file (Apache-2.0, licence
  included).
- Texture photographs (`assets/photo/`): CC0 1.0, from Poly Haven; authors and source pages are listed in
  `code/physweep/configs/photo_assets.json`.

## Uses

Intended: measuring and comparing whether video generators follow a requested physical parameter;
re-checking the paper's numbers; testing new trackers or validity checks on the same clips.
Not intended: training generators on these clips (several licences above forbid it), or treating the clips
as recordings of real physics.

## Maintenance

Questions and corrections: the Community tab of this repository.

## Citation

If you use this dataset, please cite the paper (reference to be updated on publication):

```bibtex
@article{khanbayov2026physweep,
  title   = {{PhysWeep}: measuring whether image-to-video generators realize a requested physical parameter},
  author  = {Khanbayov, Rasul and Kurban, Hasan},
  journal = {Under review},
  year    = {2026}
}
```
