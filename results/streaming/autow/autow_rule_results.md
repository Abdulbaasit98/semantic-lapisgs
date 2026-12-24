# Auto-w results (2026-12-19) — weighted transmission orders, 4 scenes × 3 seeds, models A and E

Data: stream_<scene>_s<seed>.csv (seq/imp/sem) + stream_<scene>_s<seed>_w.csv (w2/w4/w4c/w8). Metric: PSNR AUC over 20 budgets, per test view, mean over views and seeds. Script: autow/analyze.py.

## Pre-registered rule (PREDICTIONS_AUTO_W_2026-12-19.md)
r = (f2+f3)/(f0+f1), f_k = object share in layer k (mean of 3 seeds). r<0.5→w8, <1.0→w4, <1.5→w2, else imp.
Chosen: truck A/E w8 (r 0.30/0.40); train A w4 (0.86), E w2 (1.25); playroom A w4 (0.94), E w2 (1.16); drjohnson A w4 (0.79), E w2 (1.03).

## Predictions (E / A)
- P1 rule within one step of oracle: E 4/4, A 2/4. Oracle = best object AUC with whole ≥ imp−0.10 dB. For E train/playroom/drjohnson the oracle is imp (no w keeps whole within 0.10 dB) → strict trade-off in model E indoor.
- P2 gain ratio ≥0.7: met numerically (E 1.64, A 1.08), but inflated because the oracle gain is 0 where the oracle is imp; report as "rule takes object gain the constraint forbids".
- P3 rule whole > sem: E 4/4, A 3/4 (truck A tie, −0.001 dB).

## Paired Wilcoxon over views (per scene-seed, p<0.05; better/worse/n)
E: w2 vs sem whole +0.40 dB (9/0/9); w2 vs imp object +0.15 (6/0/9); w2 vs seq object +1.87 (9/0/9); w2 vs seq whole +0.18 (6/0/9); truck w8 vs seq object +3.37, whole +1.25 (3/0/3).
A: w4 vs imp object +0.73 (9/0/9); w4 vs sem whole +0.10 (9/0/9); w4 vs seq object +1.82, whole +0.93 (9/0/9); truck w8 vs seq object +2.32, whole +1.39 (3/0/3).

## Rule vs imp, whole image (cost)
E: truck −0.05, train −0.14, playroom −0.69, drjohnson −0.30. A: truck +0.29, train −0.06, playroom −0.26, drjohnson +0.11.

## Earlier weighted-order predictions (PREDICTIONS_STREAM_W)
- Monotone object↑/background↓ from imp to sem: holds in every series except E drjohnson object (w8 25.19 > sem 25.16).
- Finite w beats sem on whole in ≥3/4 scenes: yes (E w2 4/4).
- w4c loses less background than w4: mixed (E 3/4 slightly less, A 2/4); w4c acts like w≈3.

## Honest reading
Auto-w is a principled compromise, not a free lunch: it keeps most of sem's object gain over seq while recovering 0.1–0.6 dB of the whole-image loss of sem. In model A it is close to a win on both axes (truck, drjohnson whole above imp). In model E indoor, any object priority costs whole-image quality; the rule picks the mildest w (w2). Truck/train results were seen before the rule was written; playroom and drjohnson are the out-of-sample test.
