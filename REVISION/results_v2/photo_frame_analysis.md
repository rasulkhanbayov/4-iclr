# Analysis of run `photo_frame`

Metrics on VALID clips only. β = in-range faithfulness slope (1 = faithful, 0 = ignores the request).
Shares = chance-corrected variance shares of θ̂ (request / scene / noise); p-values from label permutation.

| model / system | clips | valid | 2nd-tracker confirmed | β in-range [95% CI] | Spearman ρ | PRE in | PRE out | request share (p) | scene share (p) | noise share (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| ltx2/projectile | 112 | 38 | 38 | 1.75 [0.59, 2.79] | 0.27 | 0.83 | 0.41 | 0.38 (0.002) | 0.07 (0.138) | 0.00 (0.992) |
