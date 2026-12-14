# Compute cost (seed 2, December 2026)

Times from the training logs in `results/logs/` (Google Colab, NVIDIA A100-SXM4-40GB). One chain = full 3DGS model + layer partition + 4 layers of A + 4 layers of E, including rendering and metrics.

| Scene | Time |
|---|---|
| truck | 2 h 18 min |
| train | 1 h 53 min |
| playroom | 4 h 50 min |
| drjohnson | 6 h 54 min |
| **One seed, 4 scenes** | **≈ 15.9 GPU-hours** (seed 1: ≈ 15.8 h) |

* Colab usage rate observed: ≈ 9.6 compute units/h on the A100 → ≈ 150 units per seed (≈ 15 USD at ≈ 10 USD per 100 units, pay-as-you-go; check current pricing).
* Evaluation (`eval_absolute.py`, 4 scenes, A and E): < 1 h on a T4 (≈ 1.3 units/h).
* Rated GPU power: A100 400 W, L4 72 W, T4 70 W → at most ≈ 6.4 kWh of GPU energy per seed on the A100.
* Extra cost of the method on the server (drjohnson, seed 2, from file times): multi-view voting ≈ 1 min, scoring and partition ≈ 1.3 min (the partition step also exists in the baseline). The Mask2Former segmentation is run once per scene and reused; its time was not measured.
* Extra cost for the client: none. Layer sizes are identical to the baseline, so the same number of bytes is transmitted.
