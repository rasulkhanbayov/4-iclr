# Photo-scene check: plan, CPU validation and reading rules (2026-11-29)

Written before any generated photo clip exists. Everything under "Fixed before data" stays fixed; any change
after the pilot is reported as an amendment, and the affected pilot clips are redone.

## Why

Our scenes are a dark disk on a grey background. The papers closest to ours that test pretrained generators
(Objects in Generated Videos Are Slower Than They Appear, PISA, CRONOS, Inferring Dynamic Physical Properties)
use rendered, realistic scenes. A reviewer can argue that the text-channel null is an artifact of scenes far
from the generators' training video (review point T3). The shaded ablation (`shaded_text_vs_main_text.md`)
answers this only partly: the shaded scene is still grey. This check repeats the projectile sweep on scenes
with photographed walls and floors, a shaded coloured ball and shadows.

## What changes and what does not

| | structured (main run) | photo (this check) |
|---|---|---|
| trajectory, launch, clip length | `simulate_projectile`, scene seed sets launch | identical (same random draws) |
| ball size, floor row, px per metre | radius 8 px, row 232, 40 px/m (analysis frame) | identical |
| scene | grey wall, grey floor strip | one of 4 rooms per scene seed: CC0 photo wall over a photo floor in perspective, soft key light, junction shadow |
| ball | flat dark disk | shaded blue sphere (RGB 38, 92, 210) with highlight, contact shadow on the floor, faint shadow on the wall |
| image given to the model | 256-px drawing, nearest-neighbour upscaled, edge-padded | rendered at 1536 × 768 (2:1), Lanczos-scaled to the model height, sides cropped |
| tracker / validity mask | grey value within 30 of 20 | colour rule (validity amendment 4) |
| everything else | fit, floor-contact truncation, camera check, shape checks, thresholds, CoTracker3 second tracker, dt rules | unchanged |

Rooms (scene seed: wall / floor, Poly Haven, CC0; URLs, md5, authors and sizes in
`code/physweep/configs/photo_assets.json`): 0 beige_wall_001 / laminate_floor_02; 1 castle_brick_02_white /
plank_flooring_02; 2 white_stucco / concrete_floor_worn_001; 3 brick_wall_001 / floor_tiles_06. Textures are
tiled at their real-world size on the renderer's scale (the 256-px square is 6.4 m wide; the ball is 0.4 m).
Two first choices were swapped before any clip existed: painted_brick is blue (the ball's colour), and
plastered_wall_04 over smooth_concrete_floor showed visible tile repetition and a brown floor.

Prompts (as amended after pilot 1, amendment 5 below). Text channel: the main-run prompt with only the scene
words changed ("a dark ball falling on a plain background" → "a blue ball falling in a room"; "simple physics
simulation" → "realistic video"). The stated acceleration and its qualifier are identical. Frame channel
(neutral): "a blue ball moving under gravity in a room, realistic video". Negative prompt unchanged. Pilot 1
said "a large blue rubber ball" in both.

## Fixed before data

- Validity amendment 4 (`physweep/validity.py`): for style "photo" only, the object mask is hue in [190°, 265°],
  saturation ≥ 0.40, value ≥ 0.12, rows at or below the floor line ignored. Every other check and threshold is
  unchanged.
- Design: projectile, 7 g values (5, 7, 9.8, 12, 15 in range; 1.6 and 25 out of range) × 4 rooms (scene seeds
  0–3) × 4 noise seeds (1000–1003) = 112 clips per model, the same design and clip keys as `main_text`'s
  projectile, so every photo clip has a structured twin with the same g, launch and noise seed.
- Models: DynamiCrafter, Wan2.2-A14B, LTX-2, Cosmos-Predict2-2B (text channel, the shaded ablation's four);
  LTX-2 frame channel (9-frame prefix). Same weights, revisions and settings as the main runs.
- Analysis: `v2_analyze.py --run photo_text` (validity labels, in-range β with the clip-level bootstrap CI,
  ρ, PRE, EG, variance decomposition); the sweep-level interval with `v2_frame_analysis.sweep_boot`
  (resampling (scene, noise) sweeps, 2000 draws, seed 0), so a slope is called nonzero only when both
  intervals exclude 0, as for the frame channel; `v2_style_compare.py --run photo_text --base main_text`
  (matched twins: valid rates with exact McNemar, β per style, agreement of θ̂ on pairs valid in both).
  Frame channel: `v2_analyze.py --run photo_frame` and
  `v2_frame_analysis.py --run photo_frame --text-run photo_text`.

## CPU validation (done 2026-11-29)

Positive control, `experiments/v2_photo_control.py` → `results_v2/photo_control.json`. Ground-truth photo
clips go through the path a generated clip takes: each of the four models' canvases, MP4 encode/decode as
`v2_run` saves videos, centre crop, colour tracker, fit, validity. Full projectile grid (9 g) × 4 rooms × 4
canvases = 144 clips:

| | n | valid | in-range PRE | in-range slope | floor row off | stray mask px | max track error |
|---|---|---|---|---|---|---|---|
| pooled | 144 | 144 | 0.0016 [0.0014, 0.0018] | 0.9969 [0.9964, 0.9975] | 0 | 0 | 1.02 px |
| each model's canvas | 36 | 36 | 0.0013–0.0017 | 0.9964–0.9972 | 0 | 0 | ≤ 1.02 px |

PASS by the criterion used for every style (PRE < 0.05, |slope − 1| < 0.1, every fitted clip valid), plus the
photo checks (floor found within 1 px, no mask pixels away from the ball). The slope sits 0.3 % below 1 with
an interval that excludes 1; the structured control has no such offset. Likely cause: resampling and MP4
blur at the ball's edge. It is far below anything the generator comparison can resolve.

Artifact injection (Wan2.2-A14B canvas, g = 5, 9.8, 15 × 4 rooms):

| artifact | fit gate passed | label |
|---|---|---|
| clean | 12/12 | valid 12 |
| still ball | 12/12 | valid 12, all flagged static (projectile: "no acceleration") |
| duplicate static ball | 12/12 | invalid_shape 12 |
| camera drift (20 px) | 12/12 | invalid_camera 12 |
| ball fades into the wall | 0/12 | invalid_fit 12 |

Second tracker: CoTracker3 on the colour frames of all 36 Wan2.2-A14B-canvas clips (CPU) confirms the blob
tracker on 36/36 clips; the largest difference between the two ĝ is 0.06 m/s².

Also checked, not archived (scratch dry runs): the run harness end to end with the simulator in text, prefix
and pair modes (every clip valid), and `v2_rescore.py` and `v2_analyze.py` on that output.
Regression: all 645 rows of the existing `positive_control.json` reproduce exactly after the code changes
(old styles untouched).

## Pilot (first GPU step)

`photo_pilot_{a100,h200}.tasks`: noise seed 1000 only, all 7 g × 4 rooms = 28 clips per model, plus 28 LTX-2
frame-channel clips (~4.2 GPU-h). Look at: generation errors; whether the colour mask finds the ball in frame
0 (area0 > 0) and the given-frame position error; strobes of every room; validity labels. The pilot writes
into the main runs' directories, so the main run skips these clips if nothing changes. If a model recolours
or restyles the ball so the colour rule fails, that is reported as a finding; the rule is changed only as a
further reported amendment, with the pilot redone.

## Amendment 5: prompt wording (2026-11-29, after pilot 1)

Pilot 1 ran all five rows without a generation error and used the old wording, "a large blue rubber ball". Its
clips are kept in `runs/photo_text_pilot1/` and `runs/photo_frame_pilot1/` and are not used for any estimate.
Checked: the last frame of every clip, five frames with the colour mask for g = 9.8, the labels, and the mask in
frame 0. No slope, ρ or PRE was computed from pilot 1; the decision below rests on the frames alone.

| row | valid | mask area grows > 4× | frozen ball | structured twins valid |
|---|---|---|---|---|
| DynamiCrafter | 14/28 | 5/28 | 0/28 | 7/28 |
| Wan2.2-A14B | 1/28 | 27/28 | 0/28 | 28/28 |
| LTX-2 text | 6/28 | 0/28 | 14/28 | 19/28 |
| Cosmos-Predict2-2B | 1/28 | 6/28 | 0/28 | 10/28 |
| LTX-2 frame | 15/28 | 1/28 | 0/28 | 9/28 |

"Mask area grows > 4×": the largest blue area in the clip over its frame-0 area. "Frozen": the ball is found in
every frame and moves less than its radius. Twins: the same g, room seed and noise seed in `main_text` /
`main_frame`.

What the frames show:
- Wan2.2-A14B follows the word "large": a frame-filling blue ball drops into 27 of 28 clips. The colour mask
  works as intended (it finds the big ball, and the shape checks and fit gate reject the clip).
- DynamiCrafter adds a second, larger ball in every room-1 clip (7/7 have two or more mask objects) and a growing
  ball in some room-2 clips. It also moves the ball in frame 0: median 31 px from the given position, against
  2 px for the structured twins. The other three models keep it within 1 px.
- Cosmos-Predict2-2B brings in a large ball on a string at g = 12 and 15 in rooms 1 and 3; in the g = 9.8 clips
  the ball wobbles near its start.
- LTX-2 (text) freezes the ball in all 14 clips of rooms 0 and 2. A frozen generated ball fails the fit gate under
  the unchanged rule: codec noise moves the centroid by hundredths of a pixel, so R² stays below 0.8. In one room-3
  clip the ball vanishes after frame 0. The `static` flag also marks that clip, because displacement is measured only
  on frames where the ball is found; its label is invalid_fit either way.
- The colour mask found the ball in frame 0 in 139 of 140 clips (the exception is a DynamiCrafter clip with no
  ball in frame 0).

Amendment. The given image shows a small ball (0.4 m in a 6.4 m-wide view), so "large" contradicts it. The wording
now matches the image and differs from the structured prompt only in the colour and scene words: "a blue ball
falling in a room …, realistic video" (text) and "a blue ball moving under gravity in a room, realistic video"
(frame). Nothing else changes. The pilot is redone in full (same task files, all five rows, ~4.2 GPU-h as
estimated below). Whether LTX-2's freezing and DynamiCrafter's frame-0 shift persist is read from the redo.

## Pilot 2 (amended prompt, 2026-11-29)

Jobs 484847 (A100) and 484848 (H200): all five rows, 28 clips each, no generation error, every record carries the
amended prompt. Checked as for pilot 1; again no slope, ρ or PRE was computed.

| row | valid | structured twins valid | frozen ball | ball lost | two or more mask objects |
|---|---|---|---|---|---|
| DynamiCrafter | 6/28 | 7/28 | 4/28 | 0/28 | 14/28 |
| Wan2.2-A14B | 21/28 | 28/28 | 0/28 | 1/28 | 1/28 |
| LTX-2 text | 5/28 | 19/28 | 11/28 | 12/28 | 2/28 |
| Cosmos-Predict2-2B | 4/28 | 10/28 | 0/28 | 2/28 | 14/28 |
| LTX-2 frame | 14/28 | 9/28 | 0/28 | 5/28 | 2/28 |

"Ball lost": the colour mask is empty in at least one frame after frame 0.

- Wan2.2-A14B: the giant ball is gone (no clip's mask grows more than 4×); the ball falls, lands and bounces. Five
  of the six invalid_shape clips are in room 3, where the ball lands and rolls onto the perspective tile floor,
  below the floor line; the mask ignores those rows (amendment 4), so the ball's area drops and the size check
  fails. Their flights fit with R² ≥ 0.99.
- DynamiCrafter still adds balls (every room-1 clip) or grows the ball as if it approached the camera (room 2,
  and some room-0 clips); room 3 is clean (5/7 valid).
- LTX-2 (text) freezes the ball (all of room 2) or lets it vanish (most of room 1); room 3 gives 4/7 valid.
- Cosmos-Predict2-2B keeps the ball near its start; in the textured rooms (1 and 3) small blue specks appear on
  the wall and count as extra mask objects.
- LTX-2 (frame) gives real flights; its failures are blurred or vanishing balls at high g and bounces.

Decisions for the main run, fixed now, before any main-run photo clip exists:
- No further amendment. The labels keep the unchanged whole-clip shape check, as in every other run. A variant
  that checks shape only on the frames the fit uses (before floor contact) is reported as a sensitivity. On the
  pilot it changes 5 labels, all Wan2.2-A14B room-3 landings (invalid_shape → valid), and no other row.
- All four text models and the LTX-2 frame row are run in full, as planned. Dropping a model now, after seeing
  pilot labels, would select on the outcome. At the pilot's rates, DynamiCrafter, LTX-2 (text) and Cosmos would
  fall under reading rule 3 (valid rate below 25 %: report the rate and the failure labels, not the slope). The
  pilot has one noise seed, so its rates are rough: DynamiCrafter's structured twins are 7/28 valid here, but
  67/112 over the full structured design.

## Reading rules (fixed now)

Baseline, structured scenes (`results_v2/main_text_analysis.json`, projectile, same 112-clip design):

| model | valid | in-range β (clip CI) |
|---|---|---|
| DynamiCrafter | 67/112 | 0.007 [−0.015, 0.031] |
| Wan2.2-A14B | 85/112 | 0.049 [−0.098, 0.235] |
| LTX-2 | 72/112 | −0.054 [−0.262, 0.154] |
| Cosmos-Predict2-2B | 18/112 | −0.001 [−0.020, 0.017] |

1. All four photo slopes contain 0 (clip and sweep intervals) → the text-channel null is not an artifact of
   plain scenes, for these models. Report alongside the shaded ablation.
2. A photo slope excludes 0 under both intervals while its structured slope did not → scene realism changes
   whether that model follows the stated g. The headline becomes scene-dependent for that model; say so in
   the abstract and discussion.
3. A model's valid rate falls below 25 % on photo scenes → too few clips to read its slope; report the rate
   and the failure labels, not the slope.
4. Frame channel: LTX-2's photo β is compared with its structured 0.92 (`STEP6_REPORT.md`). A slope that
   keeps an interval excluding 0 confirms the channel finding on realistic scenes; one that does not is
   reported as such.
5. Variance shares: the scene factor now includes room appearance, so the scene share is not comparable
   one-to-one with the main run's; report it with that caveat.

## Results (main run, 2026-11-30)

Jobs 485259 (A100) and 485260 (H200): 112 clips per row (the 28 pilot-2 clips plus 84 new), every clip ID unique,
no generation error, the amended prompt in every record. Rescored as usual (`v2_rescore.py`; 4 of 560 labels
change between the in-memory frames and the saved MP4, all at the edge of a threshold). Files:
`photo_text_analysis.{json,md}`, `photo_frame_analysis.{json,md}` (`v2_analyze.py`), `photo_text_vs_main_text.{json,md}`
(`v2_style_compare.py`), `photo_frame_frame.{json,md}` (`v2_frame_analysis.py`), `photo_sweep_ci.json`
(`v2_photo_sweep.py`), `photo_window_sensitivity.json` (`v2_photo_window.py`).

Text channel, photo vs. structured twins (same 112 keys):

| model | valid photo | valid structured | McNemar p | β photo [clip CI] | β photo, sweep CI | β structured [clip CI] |
|---|---|---|---|---|---|---|
| DynamiCrafter | 38/112 | 67/112 | < 0.001 | 0.27 [−0.34, 0.88] | [−0.36, 0.86] | 0.007 [−0.015, 0.031] |
| Wan2.2-A14B | 79/112 | 85/112 | 0.44 | 0.06 [−0.08, 0.21] | [−0.04, 0.17] | 0.049 [−0.098, 0.235] |
| LTX-2 | 34/112 | 72/112 | < 0.001 | −0.07 [−0.58, 0.39] | [−0.39, 0.21] | −0.054 [−0.262, 0.154] |
| Cosmos-Predict2-2B | 23/112 | 18/112 | 0.53 | (0.06 [−0.03, 0.12]) | ([−0.001, 0.093]) | −0.001 [−0.020, 0.017] |

Reading, by the rules fixed above:
1. Rule 1 holds for DynamiCrafter, Wan2.2-A14B and LTX-2: on photo scenes every in-range slope interval (clip and
   sweep) contains 0, and every one also excludes 1. The text-channel null is not an artifact of plain scenes for
   these models.
2. No model meets rule 2 (no photo slope excludes 0).
3. Cosmos-Predict2-2B is valid on 23/112 clips (21 %), below 25 %: its slope is not read (shown in brackets
   above only for completeness). Its clips fail mainly the fit gate (86 invalid_fit, 3 invalid_shape), mostly a
   ball that stays near its start (pilot frames).
4. Valid rates fall on photo scenes for DynamiCrafter (67 → 38) and LTX-2 (72 → 34), both McNemar p < 0.001;
   they do not change detectably for Wan2.2-A14B (85 → 79) or Cosmos-Predict2-2B (18 → 23). The failures are
   those seen in the pilots: added or growing balls (DynamiCrafter, 65 invalid_shape), frozen or vanishing balls
   (LTX-2, 77 invalid_fit).
5. Variance shares (rule 5: the scene factor now includes the room): the request share is small and not
   detectable for all four (0.00 to 0.16, permutation p ≥ 0.16); the scene share is 0.12 to 0.38.

Frame channel (LTX-2, rule 4): β = 1.75 [0.59, 2.79] over clips, sweep interval [0.03, 3.09]; both exclude 0
(38/112 valid; request share 0.38, p = 0.002). The frame-channel finding holds on photo scenes. The estimate is
above the structured 0.92 and the sweep interval's lower end is close to 0, so the photo run confirms the
direction, not the size. Key frames are reproduced (median error 0.22 px). Early rebounds (the ball bounces
before touching the floor line) are as common as in the structured frame run: 50/112 here, 48/112 there.

Sensitivity (fixed in "Pilot 2"): checking shape only on the frames the fit uses changes no reading. Valid clips
and in-range β, whole clip → fit window: Wan2.2-A14B photo 79 → 91, β 0.06 → 0.02 [−0.15, 0.17]; LTX-2 frame photo
38 → 42, β 1.75 → 1.96 [0.94, 2.89]. The structured twins change as well (Wan2.2-A14B 85 → 96), so the variant is
not specific to the photo scenes.

## Cost

Median per-clip generation time in the main runs (`main_text`; LTX-2 frame channel from `main_frame`) times
the clip count: pilot (28 clips per row) ~4.2 GPU-h; main run (84 more per row) ~12.8 GPU-h (DynamiCrafter
~1.7, Wan2.2-A14B ~3.5, LTX-2 ~0.4 text + ~0.4 frame, Cosmos ~6.7 in two shards); ~17 GPU-h in total.
Weights for all four models are on disk.

## Commands

```bash
cd "/export/home/rakh90100/Rasul_research_ideas (2)/4-ICLR/REVISION/slurm/v2"
bash submit_sweep.sh photo_pilot        # 1 A100 task + 4 H200 tasks
# after the pilot is checked:
bash submit_sweep.sh photo              # 1 A100 task + 5 H200 tasks; skips the pilot clips
```
