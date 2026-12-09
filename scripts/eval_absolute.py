"""
eval_absolute.py  —  Absolute (not only relative) evaluation of A vs E.

For every scene x seed x layer (L0..L3) it renders each layer at DISPLAY resolution
(full res, res1 source) and computes, per test view:
    PSNR, SSIM (whole image), LPIPS-VGG   for regions: whole / thing / stuff
Then writes
    per_view_<scene>_s<seed>.csv   (every view, every number -> full transparency)
    ABSOLUTE_TABLE.csv             (mean + median of A and E, Δ, wins, Wilcoxon p)
    ABSOLUTE_TABLE.md              (same, ready to paste into the thesis)

Run in Colab from the LapisGS repo root, after mounting Drive:
    %cd /content/lapis-gs
    !python eval_absolute.py --variants A E --seeds 0 1
Check the paths in CONFIG first (especially where variant E is stored).
"""
import os, json, argparse, csv
import numpy as np, torch
from PIL import Image
from scipy.stats import wilcoxon
import lpips
from argparse import Namespace
from scene import Scene, GaussianModel
from gaussian_renderer import render
from utils.loss_utils import ssim

# ---------------- CONFIG (same as run_all.py) ----------------
DRIVE = "/content/drive/MyDrive/thesis_runs/multi"
IT = 30000
SCENES = [("tandt", "truck"), ("tandt", "train"), ("db", "playroom"), ("db", "drjohnson")]
LAYERS = [("L0", 8), ("L1", 4), ("L2", 2), ("L3", 1)]
STUFF = [0,1,2,3,4,5,6,9,11,13,16,17,21,25,26,28,29,34,40,46,48,51,52,54,59,60,61,63,68,77,
         79,84,91,94,96,99,100,101,105,106,109,113,114,117,122,128,131,140,141,145]
MIN_PIX = 50            # mask with < 50 pixels is skipped (same rule as the thesis)
# -------------------------------------------------------------

import glob
ROOT = "/content/drive/MyDrive/thesis_runs"
def layer_dir(ds, sc, seed, V, L, r):
    """Find the layer folder anywhere under thesis_runs (E was stored in separate run folders)."""
    hits = sorted(glob.glob(f"{ROOT}/**/{sc}/s{seed}/{V}/{L}_res{r}", recursive=True))
    hits = [h for h in hits if os.path.exists(f"{h}/point_cloud/iteration_{IT}/point_cloud.ply")]
    if len(hits) > 1: print("  NOTE several copies, using:", hits[-1], "| others:", hits[:-1])
    return hits[-1] if hits else f"{DRIVE}/models/{ds}/{sc}/s{seed}/{V}/{L}_res{r}"

def src_res1(ds, sc):
    return f"./data_raw/{ds}/{sc}"   # full-res images from tandt_db.zip

def seg_dir(ds, sc):
    return f"{DRIVE}/semantic/{ds}_{sc}"

def load_scene(model_path, source_path):
    """Load a trained layer but use the FULL-RES cameras (display resolution)."""
    cfg = Namespace(sh_degree=3, source_path=source_path, model_path=model_path, images="images",
                    resolution=-1, white_background=False, data_device="cuda", eval=True,
                    depths="", train_test_exp=False)
    g = GaussianModel(3)
    sc = Scene(cfg, g, load_iteration=IT, shuffle=False)
    return g, sc

PIPE = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False)
BG = torch.zeros(3, device="cuda")

def psnr_masked(x, y, m):
    mse = ((x - y) ** 2).mean(0)[m].mean()
    return (10 * torch.log10(1.0 / mse)).item()

@torch.no_grad()
def eval_layer(model_path, ds, sc, lp):
    g, scene = load_scene(model_path, src_res1(ds, sc))
    things = torch.tensor([i for i in range(150) if i not in STUFF], device="cuda")
    out = {}
    for cam in scene.getTestCameras():
        img = render(cam, g, PIPE, BG)["render"].clamp(0, 1)
        gt = cam.original_image[:3].cuda()
        lab = torch.from_numpy(np.array(Image.open(f"{seg_dir(ds, sc)}/{cam.image_name}.png"))).long().cuda()
        if lab.shape != img.shape[1:]:
            lab = torch.nn.functional.interpolate(lab[None, None].float(), size=img.shape[1:], mode="nearest")[0, 0].long()
        m_th = torch.isin(lab, things); m_st = ~m_th; m_all = torch.ones_like(m_th)
        lp_map = lp(img[None] * 2 - 1, gt[None] * 2 - 1)[0, 0]          # spatial LPIPS map
        row = {"ssim_whole": ssim(img[None], gt[None]).item()}
        for name, m in (("whole", m_all), ("thing", m_th), ("stuff", m_st)):
            if m.sum() < MIN_PIX:
                row[f"psnr_{name}"] = row[f"lpips_{name}"] = float("nan"); continue
            row[f"psnr_{name}"] = psnr_masked(img, gt, m)
            row[f"lpips_{name}"] = lp_map[m].mean().item()
        out[cam.image_name] = row
    del g, scene; torch.cuda.empty_cache()
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["A", "E"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--out", default=f"{DRIVE}/absolute_eval")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    base, prop = a.variants[0], a.variants[1]
    lp = lpips.LPIPS(net="vgg", spatial=True).cuda().eval()
    summary = []
    for ds, sc in SCENES:
        for seed in a.seeds:
            per = {}
            for V in (base, prop):
                for L, r in LAYERS:
                    p = layer_dir(ds, sc, seed, V, L, r)
                    if not os.path.exists(f"{p}/point_cloud/iteration_{IT}/point_cloud.ply"):
                        print("MISSING", p); continue
                    print("eval", V, sc, seed, L, "<-", p, flush=True)
                    per[(V, L)] = eval_layer(p, ds, sc, lp)
            # per-view CSV (full transparency)
            with open(f"{a.out}/per_view_{sc}_s{seed}.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["variant", "layer", "view", "metric", "value"])
                for (V, L), views in per.items():
                    for v, row in views.items():
                        for k, val in row.items(): w.writerow([V, L, v, k, f"{val:.6f}"])
            # summary rows
            for L, _ in LAYERS:
                if (base, L) not in per or (prop, L) not in per: continue
                A_, E_ = per[(base, L)], per[(prop, L)]
                views = sorted(set(A_) & set(E_))
                for metric in ["psnr_thing", "lpips_thing", "psnr_stuff", "lpips_stuff",
                               "psnr_whole", "lpips_whole", "ssim_whole"]:
                    x = np.array([A_[v][metric] for v in views]); y = np.array([E_[v][metric] for v in views])
                    ok = ~(np.isnan(x) | np.isnan(y)); x, y = x[ok], y[ok]; d = y - x
                    better = (d < 0) if metric.startswith("lpips") else (d > 0)
                    try: p = wilcoxon(d).pvalue
                    except ValueError: p = float("nan")
                    summary.append(dict(scene=sc, seed=seed, layer=L, metric=metric, n=len(d),
                        A_mean=x.mean(), E_mean=y.mean(), A_median=np.median(x), E_median=np.median(y),
                        delta_median=np.median(d), E_better=f"{better.sum()}/{len(d)}", p=p))
    keys = list(summary[0].keys())
    with open(f"{a.out}/ABSOLUTE_TABLE.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(summary)
    with open(f"{a.out}/ABSOLUTE_TABLE.md", "w") as f:
        f.write(f"| Scene | Seed | Layer | Metric | {base} mean | {prop} mean | Δ median | {prop} better | p |\n|---|---|---|---|---|---|---|---|---|\n")
        for s in summary:
            dec = 4 if "lpips" in s["metric"] or "ssim" in s["metric"] else 2
            f.write(f"| {s['scene']} | {s['seed']} | {s['layer']} | {s['metric']} | {s['A_mean']:.{dec}f} | "
                    f"{s['E_mean']:.{dec}f} | {s['delta_median']:+.{dec+1}f} | {s['E_better']} | {s['p']:.2g} |\n")
    print("DONE ->", a.out)

if __name__ == "__main__":
    main()
