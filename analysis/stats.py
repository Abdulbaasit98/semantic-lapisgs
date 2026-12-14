"""Paired statistics of E vs A for every scene, seed, layer and metric.

Reads  results/per_view/per_view_<scene>_s<seed>.csv  (written by scripts/eval_absolute.py)
Writes results/stats_3seeds.csv and prints the 12-run summary used in the thesis.

Per (scene, seed, layer, metric): mean of A and E over test views, median of the per-view
difference E - A with a 95 % bootstrap CI (5000 resamples), number of views where E is
better, two-sided Wilcoxon signed-rank p-value, matched-pairs rank-biserial r, and the
Holm-corrected p-value over the four scenes (per seed, layer and metric).
"""
import argparse, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, rankdata

SCENES = ["truck", "train", "playroom", "drjohnson"]
LAYERS = ["L0", "L1", "L2", "L3"]

def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); cur = 0.0
    for i, j in enumerate(order):
        cur = max(cur, min(1.0, (m - i) * ps[j])); adj[j] = cur
    return adj

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_view", default="results/per_view")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results/stats_3seeds.csv")
    a = ap.parse_args()
    rng = np.random.default_rng(0); rows = []
    for s in SCENES:
        for sd in [int(x) for x in a.seeds.split(",")]:
            d = pd.read_csv(os.path.join(a.per_view, f"per_view_{s}_s{sd}.csv"), dtype={"view": str})
            p = d.pivot_table(index=["layer", "metric", "view"], columns="variant", values="value")
            for (lay, met), g in p.groupby(level=[0, 1]):
                g = g.dropna(); dd = (g["E"] - g["A"]).values
                good = -dd if "lpips" in met else dd          # >0 means E is better
                n = len(dd)
                pv = wilcoxon(dd).pvalue if np.any(dd != 0) else 1.0
                nz = dd != 0; rk = rankdata(np.abs(dd[nz]))
                wp, wm = rk[good[nz] > 0].sum(), rk[good[nz] < 0].sum()
                bs = np.median(rng.choice(dd, (5000, n), replace=True), axis=1)
                rows.append(dict(scene=s, seed=sd, layer=lay, metric=met, n=n,
                                 A=g["A"].mean(), E=g["E"].mean(), med=np.median(dd),
                                 lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                                 wins=int((good > 0).sum()), p=pv, rb=(wp - wm) / (wp + wm)))
    R = pd.DataFrame(rows); R["p_holm"] = np.nan
    for _, g in R.groupby(["seed", "layer", "metric"]):
        R.loc[g.index, "p_holm"] = holm(g.p.values)
    R.to_csv(a.out, index=False); print("wrote", a.out, len(R), "rows\n")
    print(f"{'metric':12s} layer   A -> E (mean of runs)   E better   significant better / worse")
    for met in ["psnr_thing", "lpips_thing", "psnr_stuff", "psnr_whole", "ssim_whole"]:
        for lay in LAYERS:
            x = R[(R.metric == met) & (R.layer == lay)]
            good = (x.med < 0) if "lpips" in met else (x.med > 0)
            d = 4 if ("lpips" in met or "ssim" in met) else 2
            print(f"{met:12s} {lay}   {x.A.mean():.{d}f} -> {x.E.mean():.{d}f}   {int(good.sum())}/{len(x)}   "
                  f"{int(((x.p < .05) & good).sum())} / {int(((x.p < .05) & ~good).sum())}")

if __name__ == "__main__":
    main()
