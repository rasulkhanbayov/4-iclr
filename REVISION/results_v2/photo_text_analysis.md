# Analysis of run `photo_text`

Metrics on VALID clips only. β = in-range faithfulness slope (1 = faithful, 0 = ignores the request).
Shares = chance-corrected variance shares of θ̂ (request / scene / noise); p-values from label permutation.

| model / system | clips | valid | 2nd-tracker confirmed | β in-range [95% CI] | Spearman ρ | PRE in | PRE out | request share (p) | scene share (p) | noise share (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| cosmos2_2b/projectile | 112 | 23 | 23 | 0.06 [-0.03, 0.12] | 0.14 | 0.89 | 0.82 | 0.16 (0.164) | 0.29 (0.002) | 0.28 (0.002) |
| dynamicrafter/projectile | 112 | 38 | 31 | 0.27 [-0.34, 0.88] | 0.14 | 0.71 | 0.63 | 0.07 (0.251) | 0.35 (0.002) | 0.07 (0.122) |
| ltx2/projectile | 112 | 34 | 31 | -0.07 [-0.58, 0.39] | 0.12 | 0.59 | 0.92 | 0.11 (0.186) | 0.38 (0.002) | 0.16 (0.018) |
| wan22_i2v_a14b/projectile | 112 | 79 | 77 | 0.06 [-0.08, 0.21] | 0.07 | 0.76 | 0.66 | 0.00 (0.996) | 0.12 (0.002) | 0.36 (0.002) |
