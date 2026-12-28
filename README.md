# Semantic-Aware Layer Assignment for Progressive 3D Gaussian Splatting Streaming

**Important objects first — earlier, sharper, faster.** Code, results, thesis and slides of the M.S. thesis of **Abduganiev Abdulvosit** (Smart Media & Network Lab, Department of Integrated IT Engineering, Seoul National University of Science and Technology; advisor Prof. Dong Ho Kim), February 2027.

Layered 3D Gaussian Splatting ([LapisGS](https://github.com/nus-vv-streams/lapis-gs)) streams a scene as four cumulative layers L0 → L3. On a slow network the viewer looks at the first layers for a long time, and there the important objects are blurry, because the layers are built and sent by photometric importance only. This repository uses **semantics in two places**:

1. **Layer construction (offline):** every Gaussian is labelled object (*thing*) or background (*stuff*) from Mask2Former (ADE20K) segmentations by contribution-weighted multi-view voting, and object Gaussians get the class weight ω = 0.5 in the layer score (model **E**), so that their fine detail is trained in the higher-resolution layers.
2. **Transmission order (online, no retraining):** the 10 % most important Gaussians of **every** layer are sent first, then the object Gaussians with a priority **w**, then the rest; **w is chosen automatically** for each scene as the strongest priority that keeps the whole image at least at the level of the final LapisGS model sent layer by layer.

Together this is **SALS** (semantic-aware layered streaming).

![SALS overview](figures/sals_overview.png)

## Highlights (4 scenes × 3 seeds = 12 runs, vs. the real LapisGS viewer at the same amount of data)

| | LapisGS | **SALS** |
|---|---|---|
| Object PSNR after L0 (25 % of the data) | 17.36 dB | **20.91 dB** (+3.55, better in 12/12 runs) |
| Object LPIPS after L0 (lower is better) | 0.573 | **0.415** (12/12) |
| Object PSNR after L1 (50 %) | 20.93 dB | **22.91 dB** (+1.98, 10/12) |
| Data needed for the object PSNR of the LapisGS L0 model | 25 % | **10 %** in every scene and seed (2.5× earlier) |
| Data needed for the object PSNR of the LapisGS L0+L1 model | 50 % | 10 % truck, 30 % drjohnson, 40 % playroom, 45 % train (1.1–5× earlier) |
| Whole image after L0 | 18.80 dB | 18.91 dB (mean about equal, but truck +2.5, train −0.3, drjohnson −0.3, playroom −1.5 dB) |
| Background after L0 / L1 (the cost) | 19.69 / 22.99 dB | 18.22 / 20.20 dB (−1.47 / −2.78) |

No retraining for the transmission order, no extra transmitted data, LapisGS-compatible layers.

## Method

### Transmission order

![Transmission orders](figures/sals_transmission_order.png)

| Step | Formula | Meaning |
|---|---|---|
| Base | B = ∪ₖ Top_{n_k}(L_k by I), n_k = round(0.1·\|L_k\|) | the most important 10 % of every layer → a coarse but complete scene |
| Queue | t_i = r_i / R | position of every other Gaussian in the layer-then-importance queue (0 = front) |
| Send time | τ_i = t_i / W_i, W_i = 1 + (w − 1)·o_i | background keeps its place, objects (o_i = 1) move w times closer to the front; w = 1 is `imp`, w = ∞ is `sem` |
| Automatic w | w* = argmax_{w∈{1,2,4,8,∞}} Q_obj(w) s.t. Q_whole(w) ≥ Q_whole(LapisGS order) | Q = mean PSNR over budgets 5–50 %; chosen leave-one-scene-out → truck 8, train 8, playroom ∞, drjohnson 8 |

Also tested: confidence-weighted priority `w4c` (W_i = 1 + (w − 1)·o_i·q_i) and budget-dependent priority `wt2`/`wt3` (τ_i = t_i^p for objects).

## Results of SALS

### Layer by layer (mean of 12 runs; (k/l) = runs significantly better / worse, paired Wilcoxon over test views, p < 0.05)

| Object PSNR (dB) | L0 (25 %) | L1 (50 %) | L2 (75 %) | L3 (100 %) |
|---|---|---|---|---|
| LapisGS (A, layer by layer) | 17.36 | 20.93 | 23.92 | 24.92 |
| E, layer by layer | 17.42 | 20.90 | 23.95 | 25.02 |
| **SALS** (E + automatic w) | **20.91** (+3.55, 12/0) | **22.91** (+1.98, 10/0) | 24.39 (+0.47, 8/0) | 25.02 |

| Object LPIPS ↓ | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| LapisGS | 0.573 | 0.449 | 0.341 | 0.308 |
| **SALS** | **0.415** (12/0) | **0.354** (12/0) | **0.318** (12/0) | **0.301** (12/0) |

| Whole / background PSNR (dB) | L0 | L1 | L2 | L3 whole |
|---|---|---|---|---|
| LapisGS | 18.80 / 19.69 | 22.17 / 22.99 | 24.81 / 25.45 | 25.67 |
| SALS | 18.91 / 18.22 | 20.91 / 20.20 | 24.48 / 24.65 | 25.68 |

E sent layer by layer equals LapisGS in L0–L1: the early gain comes from the transmission order.

![Object PSNR vs data received](figures/fig_sals_object_curve.png)

### Per scene (object PSNR, mean of 3 seeds)

| Scene | LapisGS L0 | SALS L0 | LapisGS L1 | SALS L1 | Data for LapisGS-L0 quality | Data for LapisGS-L1 quality |
|---|---|---|---|---|---|---|
| truck | 14.62 | **21.34** | 18.48 | **22.91** | 10 % (2.5×) | 10 % (5×) |
| train | 14.25 | **16.36** | 17.49 | **18.41** | 10 % (2.5×) | 45 % (1.1×) |
| playroom | 19.71 | **22.05** | 23.56 | **24.86** | 10 % (2.5×) | 40 % (1.25×) |
| drjohnson | 20.87 | **23.91** | 24.18 | **25.46** | 10 % (2.5×) | 30 % (1.7×) |

LapisGS = its real stage models (L0, L0+L1). Data shares are the smallest 5 % step at which SALS reaches their object PSNR; reproduce with `python analysis/check_vs_real_lapisgs.py`.

### Visual results (model E, 25 % of the data)

Red-box zoom on the object, every scene: layer order on the final model with unsent Gaussians hidden (`seq`; the real LapisGS L0 model is better, 17.36 against 15.49 dB on average), importance order (`imp`), objects first (`sem`) and ground truth. SALS uses `sem` for playroom and w = 8 (between `imp` and `sem`) for the other scenes.

![Red-box zoom, model E](figures/sals_redbox_zoom_E.png)

<details>
<summary>Full views at 10 / 25 / 50 % of the data, all scenes (model E)</summary>

![Full views, model E](figures/sals_redbox_grid_E.png)

</details>

### Effect of w and its automatic choice

Larger w → sharper objects, less background (at 25 %, model E: object 20.16 → 20.41 → 20.74 → 20.94 → 21.12 dB and background 18.95 → 18.88 → 18.71 → 18.47 → 17.70 dB for w = 1, 2, 4, 8, ∞).

![Trade-off per scene](figures/fig_sals_tradeoff.png)

### Costs and limitations (reported openly)

* The background arrives later: −1.47 dB after L0 and −2.78 dB after L1 on average, worst on playroom (−3.30 and −5.76 dB); the whole image is +0.11 dB after L0 and −1.26 dB after L1 on average, and it is lower than the LapisGS stage models on train, playroom and drjohnson.
* The rule for w uses a weaker reference, the final LapisGS model sent layer by layer with unsent Gaussians hidden; against it the whole image is +0.73 dB over 5–50 % (6/0). On held-out playroom the condition is missed by 0.3 dB.
* On playroom itself the chosen w = ∞ falls about 0.3 dB below the LapisGS order on the whole image; the selection rule was defined after the results and is validated leave-one-scene-out on four scenes.
* Bytes of LapisGS opacity updates are not counted (in favour of LapisGS); "slow network" means a small data budget, not a measured network trace.
* Pre-registrations: `results/preregistration/PREDICTIONS_AUTO_W.txt`, `PREDICTIONS_TIME_W.txt`; outcomes in `results/streaming/autow/`. Full tables: `results/streaming/tables/layer_by_layer_vs_lapisgs.md`.

## Layer assignment study (semantics in layer construction only)

### Layer models A and E, sent layer by layer (12 runs, display resolution)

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

Pushing objects into the early, low-resolution layers makes them worse (*mirror effect*), because L0 is trained on 1/8-size images and then frozen; E (ω = 0.5) moves object detail to sharper layers instead. Alone, this changes the early layers very little — which motivated the semantic transmission order above.

## Thesis and slides

* [`thesis/Thesis_Abduganiev_v7.pdf`](thesis/Thesis_Abduganiev_v7.pdf) — thesis with the semantic transmission order (LaTeX sources in `thesis/`).
* [`presentation/Defense_SALS_Abduganiev_v2.pdf`](presentation/Defense_SALS_Abduganiev_v2.pdf) — 25-slide re-presentation (SMN Lab template; `presentation/build_deck.py` rebuilds it).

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

## Citation

```bibtex
@mastersthesis{abduganiev2027semantic,
  author = {Abduganiev, Abdulvosit},
  title  = {Semantic-Aware Layer Assignment for Progressive 3D Gaussian Splatting Streaming},
  school = {Seoul National University of Science and Technology},
  year   = {2027}
}
```

## Note on AI assistance
As declared in the thesis, an AI assistant (Claude, Anthropic) helped with parts of the code (notably `eval_absolute.py` and the analysis scripts) and with editing. All experiments were run, and all results checked, by the author.
