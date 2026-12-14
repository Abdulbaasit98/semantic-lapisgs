# Pilot variants on truck, seed 0 (layer-resolution protocol)

Raw tables as written by the evaluation cells of the experiment notebook. Each layer is evaluated at its own training resolution. Values are median per-view differences versus the baseline A (or AS for CS); `(k/32, p=…)` = views in which the variant is better and the paired Wilcoxon p-value. Some labels are in Uzbek: *yaxshi* = better, *A ga nisbatan* = versus A, *obyektlar* = objects, *fon* = background.

| File | Content |
|---|---|
| `truck_s0_masked_table.txt` | B, C, D versus A — vehicle, thing (object) and stuff (background) masks |
| `truck_s0_AS_CS_E_table.txt` | CS versus AS (all layers at full resolution) and E versus A |
| `HR2_masked_table.txt` | HR versus A, clean rerun (truck and playroom); thesis Table 5.9. An earlier HR run was discarded because two processes wrote into the same folders |
| `ABCD_table.txt` | Whole-image PSNR / SSIM / LPIPS of A, B, C, D per layer |

These variants were pilots: all of them made the object worse, so they were not extended to more scenes or seeds.
