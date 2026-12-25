# w(t) results — budget-dependent object weight, model E, 4 scenes × 3 seeds

Orders wt2, wt3: after the 10% base, object send time tau = t^p (p = 2, 3), background tau = t (w(t) = t^(1-p)).
Model E only. Metric: PSNR AUC (5–100%) and low-budget mean (5–25%). Script: analysis/streaming/time_w.py; figure: autow/wt_tradeoff.png.

## Object / whole PSNR AUC, 5–100% (dB)
- truck: imp 21.41/20.08, w2 21.83/20.04, w4 22.02/20.03, sem 22.15/19.98, wt2 21.81/20.04, wt3 21.98/20.01
- train: imp 18.14/18.45, w2 18.23/18.31, w4 18.28/18.23, sem 18.28/18.12, wt2 18.22/18.36, wt3 18.25/18.30
- playroom: imp 24.14/24.67, w2 24.24/23.98, w4 24.36/23.77, sem 24.46/23.38, wt2 24.29/24.25, wt3 24.36/24.00
- drjohnson: imp 24.83/25.23, w2 25.07/24.92, w4 25.15/24.76, sem 25.16/24.50, wt2 25.06/25.04, wt3 25.14/24.89

## Pre-registered predictions (results/preregistration/PREDICTIONS_TIME_W.txt)
- P1 wt2 whole within 0.10 dB of imp: 2/4 (playroom −0.42, drjohnson −0.19) — not met.
- P2 wt2 object ≥ w2: 1/4 — not met (practically equal, mean +0.002 dB).
- P3 wt2 or wt3 not dominated by any constant w: 3/4 — met.

## Reading
At equal object quality, w(t) keeps more of the whole image than constant w in train and the indoor scenes
(playroom wt3 vs w4: object 24.36 = 24.36, whole 24.00 vs 23.77). In truck, constant w8 is better.
