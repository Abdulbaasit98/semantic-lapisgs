# Semantic-Aware Layer Assignment for Progressive 3D Gaussian Splatting Streaming

Code for the M.S. thesis of **Abduganiev Abdulvosit** (Department of Integrated IT Engineering, Seoul National University of Science and Technology; advisor Prof. Dong Ho Kim).

The method adds a semantic class weight to the importance score that builds the layers of [LapisGS](https://github.com/nus-vv-streams/lapis-gs) (top-down mode). Object Gaussians receive weight 0.5 (variant E), so that their fine details are trained in the higher-resolution layers.

## Files

| File | Purpose |
|---|---|
| `scripts/seg_images.py` | Mask2Former (ADE20K) segmentation of every training image |
| `scripts/label_gaussians.py` | Contribution-weighted multi-view voting: one class label per Gaussian |
| `scripts/score_sort_partition_mod.py` | Score modes A–E (I, I·p, I·w, I·w·p) and equal-size layer partition |
| `scripts/eval_absolute.py` | Masked evaluation at display resolution (PSNR, SSIM, LPIPS) and paired Wilcoxon tests |
| `results/ABSOLUTE_TABLE.csv` | Absolute results of baseline A and proposed E for 4 scenes × 2 seeds × 4 layers |

## Requirements

The scripts run inside a clone of the LapisGS repository and import its modules (`scene`, `gaussian_renderer`, `prune`).

```
git clone --recursive https://github.com/nus-vv-streams/lapis-gs.git
cd lapis-gs
pip install --no-build-isolation submodules/diff-gaussian-rasterization submodules/simple-knn
pip install -r ../requirements.txt
cp ../scripts/*.py .
```

## Usage (one scene)

```
python seg_images.py --images <scene>_res1/images --out semantic/<scene>
python label_gaussians.py -m <full_model> --iteration 30000 --seg_dir semantic/<scene> --out_dir <full_model>/semantic
python score_sort_partition_mod.py -m <full_model> --iteration 30000 --out_dir <E>/buckets \
       --score_mode semantic --class_weights <weights_0.5.npy>
# train layers L0..L3 with the LapisGS train.py (--init_gs_path, --foundation_gs_path, --dynamic_opacity)
python eval_absolute.py --variants A E --seeds 0 1
```

Datasets: Tanks and Temples (truck, train) and Deep Blending (playroom, drjohnson) from the official 3DGS release.

## Note on AI assistance
As declared in the thesis, an AI assistant helped with parts of the code (notably `eval_absolute.py`) and with editing; all experiments were run and checked by the author.
