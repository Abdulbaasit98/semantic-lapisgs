# Semantic-Aware Layer Assignment for Progressive 3D Gaussian Splatting Streaming

Code, results and figures of the M.S. thesis of **Abduganiev Abdulvosit** (Department of Integrated IT Engineering, Seoul National University of Science and Technology; advisor Prof. Dong Ho Kim), February 2027.

The method adds a semantic class weight to the importance score that builds the four layers of [LapisGS](https://github.com/nus-vv-streams/lapis-gs) (top-down mode). Every Gaussian is labelled as object (*thing*) or background (*stuff*) by Mask2Former (ADE20K) segmentation and contribution-weighted multi-view voting. The proposed variant **E** gives object Gaussians the weight **w = 0.5** (background w = 1), so that their fine details are trained in the higher-resolution layers, while the layer sizes — and therefore the transmitted bytes — stay exactly as in the baseline **A**.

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
| `notebooks/seed2_experiments_colab.ipynb` | Colab notebook used for seed 2 (training and evaluation) |
| `results/per_view/` | Per-view values of A and E, 4 scenes × 3 seeds (output of `eval_absolute.py`) |
| `results/ABSOLUTE_TABLE_seeds0-1.csv`, `results/ABSOLUTE_TABLE_seed2.csv` | Summary tables written by `eval_absolute.py` |
| `results/stats_3seeds.csv` | Statistics used in the thesis (output of `analysis/stats.py`) |
| `results/pilot_truck_seed0/` | Raw tables of the pilot variants B, C, D, HR, AS, CS |
| `results/preregistration/` | Predictions and success criteria written before each experiment |
| `results/compute_cost.md`, `results/logs/` | Training time, GPU and cost; seed-2 training logs |
| `figures/` | Result figures of the thesis and the defense |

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

Datasets: Tanks and Temples (truck, train) and Deep Blending (playroom, drjohnson) from the official 3DGS release; every eighth image is a test view.

## Note on AI assistance
As declared in the thesis, an AI assistant (Claude, Anthropic) helped with parts of the code (notably `eval_absolute.py` and the analysis scripts) and with editing. All experiments were run, and all results checked, by the author.
