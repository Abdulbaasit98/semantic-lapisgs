# Semantic-Aware Layer Assignment for Progressive 3D Gaussian Splatting Streaming

Code, results and figures of the M.S. thesis of **Abduganiev Abdulvosit** (Department of Integrated IT Engineering, Seoul National University of Science and Technology; advisor Prof. Dong Ho Kim), February 2027.

The method adds a semantic class weight to the importance score that builds the four layers of [LapisGS](https://github.com/nus-vv-streams/lapis-gs) (top-down mode). Every Gaussian is labelled as object (*thing*) or background (*stuff*) by Mask2Former (ADE20K) segmentation and contribution-weighted multi-view voting. The proposed variant **E** gives object Gaussians the weight **w = 0.5** (background w = 1), so that their fine details are trained in the higher-resolution layers, while the layer sizes — and therefore the transmitted bytes — stay exactly as in the baseline **A**.

After the defense (December 2026) the semantics is also used in **transmission**: a new sending order (base from every layer → objects with a priority w → the rest), with w chosen automatically per scene. Layer construction (E) plus semantic transmission is called **SALS** (semantic-aware layered streaming); see [the SALS section](#semantic-transmission-order--sals-december-2026).

## Main result (4 scenes × 3 seeds = 12 runs, display resolution)

| Metric (A / E) | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| Object PSNR (dB) ↑ | 17.36 / 17.42 (9/12) | 20.93 / 20.90 (5/12) | 23.92 / 23.95 (9/12) | 24.92 / 25.02 (11/12) |
| Object LPIPS ↓ | 0.573 / 0.571 (12/12) | 0.449 / 0.448 (8/12) | 0.341 / 0.336 (12/12) | 0.308 / 0.301 (12/12) |
| Background PSNR (dB) ↑ | 19.69 / 19.67 (6/12) | 22.99 / 23.01 (11/12) | 25.45 / 25.44 (6/12) | 26.26 / 26.22 (2/12) |
| Whole-image PSNR (dB) ↑ | 18.80 / 18.83 (9/12) | 22.17 / 22.18 (8/12) | 24.81 / 24.82 (10/12) | 25.67 / 25.68 (9/12) |

Means over the 12 runs; (k/12) = runs in which E is better.

* Object LPIPS at L3 is better in **12 of 12** runs, all significant (paired Wilcoxon over test views); after Holm correction over the four scenes it stays significant in all four scenes for every seed.
* Object PSNR at L0 is significantly higher in 7 of 12 runs and significantly lower in none. The largest gain is on truck at L3: **+0.33 / +0.29 / +0.27 dB** for seeds 0 / 1 / 2.
* Costs, reported openly: object PSNR at L1 is significantly lower in 5 of 12 runs, and background PSNR at L3 is significantly lower in 5 of 12 runs (−0.05 dB on average). E redistributes quality from the background to the objects; the whole image is practically unchanged.

### Other assignment rules (pilot, truck, seed 0, layer-resolution protocol)

| Variant | Score | Object ΔPSNR L1 / L2 / L3 (dB) |
|---|---|---|
| B | I × p (visibility) | −0.04 / −0.09 / −0.19 |
| C | I × w, w_thing = 2 (objects earlier) | −0.06 / −0.15 / −0.23 |
| D | I × w × p, w_thing = 2 | −0.09 / −0.28 / −0.42 |
| HR | L0: Gaussians resolvable at 1/8 resolution, by D score | −0.16 / −0.24 / −0.24 |
| CS vs AS | as C / A, all layers trained at full resolution (control) | +0.01 / +0.02 / +0.02 |
| **E** | I × w, w_thing = 0.5 (object details later) | **+0.08 / +0.20 / +0.32** |

Pushing objects into the early, low-resolution layers makes them worse (*mirror effect*: the background improves instead); removing the coupling between layer and training resolution removes the harm. The pilots were not extended to more scenes or seeds because all of them made the object worse.

## Semantic transmission order — SALS (December 2026)

No retraining: the final model E is sent in a new order, and the viewer renders only the Gaussians received so far (budget b = 5 %, 10 %, …, 100 % of the Gaussians; unsent Gaussians get opacity 0).

1. **Base:** the 10 % most important Gaussians (by I) of **every** layer L0–L3.
2. **Queue:** all other Gaussians in LapisGS order (layer, then I); position t = rank / number left.
3. **Send time:** τ = t / W, with W = w for object Gaussians and W = 1 for background. w = 1 is `imp`, w = ∞ is `sem`.
4. **Automatic w:** w* = argmax over w ∈ {1, 2, 4, 8, ∞} of the object PSNR (mean over 5–50 %), subject to whole-image PSNR ≥ LapisGS order; chosen **leave-one-scene-out** (from the other three scenes). Picks: truck 8, train 8, playroom ∞, drjohnson 8.

### Result vs. the real LapisGS stage models (12 runs; (k/l) = runs significantly better / worse, paired Wilcoxon over views)

| Object PSNR (dB) | L0 (25 %) | L1 (50 %) | L2 (75 %) | L3 (100 %) |
|---|---|---|---|---|
| LapisGS (A, layer by layer) | 17.36 | 20.93 | 23.92 | 24.92 |
| E, layer by layer | 17.42 | 20.90 | 23.95 | 25.02 |
| **SALS** (E + automatic w) | **20.91** (+3.55, 12/0) | **22.91** (+1.98, 10/0) | 24.39 (+0.47, 8/0) | 25.02 |

| Whole / background PSNR (dB) | L0 | L1 | L2 | L3 whole |
|---|---|---|---|---|
| LapisGS | 18.80 / 19.69 | 22.17 / 22.99 | 24.81 / 25.45 | 25.67 |
| SALS | 18.91 / 18.22 | 20.91 / 20.20 | 24.48 / 24.65 | 25.68 |

* Object LPIPS is better at every layer in 12 of 12 runs (L0: 0.573 → 0.415).
* Objects reach LapisGS's L1 object quality with 10 % (truck), 15 % (drjohnson), 20 % (playroom) and 30 % (train) of the data, i.e. 1.7–5× earlier.
* Cost, reported openly: the background arrives later (L0 −1.47 dB, L1 −2.78 dB), and the whole image is −1.26 dB at exactly 50 %. Averaged over 5–50 % the whole image is +0.73 dB above the LapisGS order (6/0). On playroom itself the chosen sem falls about 0.3 dB below the LapisGS order on the whole image.
* Also tested: confidence-weighted w (`w4c`) and budget-dependent w(t) (`wt2`, `wt3`, τ = t^p for objects); pre-registrations in `results/preregistration/PREDICTIONS_AUTO_W.txt` and `PREDICTIONS_TIME_W.txt`, outcomes in `results/streaming/autow/`.
* Bytes of LapisGS opacity updates are not counted (in favour of LapisGS). "Slow network" means a small data budget, not a measured network trace.

Full tables: `results/streaming/tables/layer_by_layer_vs_lapisgs.md` (every run and test) and `streaming_results_full.md` (all orders and methods).

## Repository layout

| Path | Content |
|---|---|
| `scripts/seg_images.py` | Mask2Former (ADE20K, Swin-L) segmentation of every training image |
| `scripts/label_gaussians.py` | Contribution-weighted multi-view voting: one class label per Gaussian |
| `scripts/score_sort_partition_mod.py` | Score modes (I, I·p, I·w, I·w·p) and equal-size layer partition |
| `scripts/run_all.py` | Experiment driver used in Colab (scenes × seeds × variants; `SEEDS_ENV`, `ONLY`, `VARS`) |
| `scripts/eval_absolute.py` | Masked evaluation at display resolution (PSNR, SSIM, LPIPS) per test view |
| `analysis/stats.py` | Paired statistics for every scene, seed, layer and metric → `results/stats_3seeds.csv` |
| `analysis/make_figures.py` | Figures from the statistics |
| `analysis/visible_differences.py` | Green/red windows where E or A is closest to the photo |
| `scripts/stream_eval.py` | Transmission-order evaluation (seq, imp, sem, w2/w4/w8/w4c, wt2/wt3) at budgets 5–100 % → `stream_<scene>_s<seed>*.csv` |
| `scripts/stream_samples.py` | Rendered sample images of the orders at 10 / 25 / 50 % |
| `analysis/stream_analysis.py` | Area under the quality-vs-bytes curve, LapisGS stage models vs orders |
| `analysis/streaming/` | SALS analysis: `autow_loso.py` (automatic w, leave-one-scene-out), `autow_rule.py` (pre-registered rule), `time_w.py`, `layer_by_layer.py`, `full_tables.py` + `full_tables_md.py`, figures (`fig_sals.py`, `fig_redbox.py`, `fig_autow.py`, `fig_time_w.py`) |
| `results/streaming/data/` | Raw streaming results, 4 scenes × 3 seeds (`stream_data`: seq/imp/sem; `stream_w`: weighted orders + meta; `stream_wt`: w(t)) |
| `results/streaming/tables/`, `results/streaming/autow/` | Tables and statistics written by the scripts above |
| `results/streaming/samples/` | Sample grids from `stream_samples.py` (input of `fig_redbox.py`) |
| `notebooks/seed2_experiments_colab.ipynb` | Colab notebook used for seed 2 (training and evaluation) |
| `results/per_view/` | Per-view values of A and E, 4 scenes × 3 seeds (output of `eval_absolute.py`) |
| `results/ABSOLUTE_TABLE_seeds0-1.csv`, `results/ABSOLUTE_TABLE_seed2.csv` | Summary tables written by `eval_absolute.py` |
| `results/stats_3seeds.csv` | Statistics used in the thesis (output of `analysis/stats.py`) |
| `results/pilot_truck_seed0/` | Raw tables of the pilot variants B, C, D, HR, AS, CS |
| `results/preregistration/` | Predictions and success criteria written before each experiment |
| `results/compute_cost.md`, `results/logs/` | Training time, GPU and cost; seed-2 training logs |
| `figures/` | Result figures of the thesis and the defense |
| `thesis/` | LaTeX sources and compiled PDF of the thesis (v7, with the semantic transmission order) |
| `presentation/` | Re-presentation slides (SMN Lab template) and the script that builds them |

Model checkpoints (several GB per scene and seed) are not included.

## Reproduce

The scripts run inside a clone of the LapisGS repository and import its modules (`scene`, `gaussian_renderer`, `prune`).

```bash
git clone --recursive https://github.com/nus-vv-streams/lapis-gs.git
cd lapis-gs
pip install --no-build-isolation submodules/diff-gaussian-rasterization submodules/simple-knn
pip install -r ../requirements.txt
cp ../scripts/*.py .
```

One scene by hand:

```bash
python seg_images.py --images <scene>_res1/images --out semantic/<scene>
python label_gaussians.py -m <full_model> --iteration 30000 --seg_dir semantic/<scene> --out_dir <full_model>/semantic
python score_sort_partition_mod.py -m <full_model> --iteration 30000 --out_dir <E>/buckets \
       --score_mode semantic --class_weights <w_things05.npy>
# train layers L0..L3 with the LapisGS train.py (--init_gs_path, --foundation_gs_path, --dynamic_opacity)
python eval_absolute.py --variants A E --seeds 0 1 2
```

All scenes and seeds: `run_all.py` (expects Google Drive paths as in the Colab notebook), for example
`SEEDS_ENV=2 ONLY=tandt_truck_s2 VARS=A,E python run_all.py`. The variants W025 and W075 (object weight 0.25 and 0.75) are defined in the driver but were not run.

Statistics and figures from the saved per-view results (no GPU needed):

```bash
python analysis/stats.py
python analysis/make_figures.py
```

Transmission orders (GPU, inside the LapisGS clone) and their analysis (no GPU):

```bash
python stream_eval.py                                            # seq, imp, sem
python stream_eval.py --orders w2 w4 w8 w4c --suffix _w          # weighted orders
python stream_eval.py --variants E --orders wt2 wt3 --suffix _wt # w(t)
python analysis/streaming/autow_loso.py                          # picks of the automatic w
python analysis/streaming/layer_by_layer.py                      # tables/layer_by_layer_vs_lapisgs.md
python analysis/streaming/fig_sals.py
```

Datasets: Tanks and Temples (truck, train) and Deep Blending (playroom, drjohnson) from the official 3DGS release; every eighth image is a test view.

## Note on AI assistance
As declared in the thesis, an AI assistant (Claude, Anthropic) helped with parts of the code (notably `eval_absolute.py` and the analysis scripts) and with editing. All experiments were run, and all results checked, by the author.
