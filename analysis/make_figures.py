"""Figures of the thesis results from results/stats_3seeds.csv (run analysis/stats.py first)."""
import argparse, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.colors as mc

SC = ["truck", "train", "playroom", "drjohnson"]; L = ["L0", "L1", "L2", "L3"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stats", default="results/stats_3seeds.csv"); ap.add_argument("--out", default="figures")
    a = ap.parse_args(); R = pd.read_csv(a.stats); os.makedirs(a.out, exist_ok=True)
    q = lambda s, sd, l, m: R[(R.scene == s) & (R.seed == sd) & (R.layer == l) & (R.metric == m)].iloc[0]
    seeds = sorted(R.seed.unique())
    # absolute object PSNR per layer
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.3)); ls = {0: "-", 1: "--", 2: ":"}
    for k, s in enumerate(SC):
        for sd in seeds:
            ax[k].plot(L, [q(s, sd, l, "psnr_thing").A for l in L], ls[sd], marker="o", color="gray", label=f"A, seed {sd}")
            ax[k].plot(L, [q(s, sd, l, "psnr_thing").E for l in L], ls[sd], marker="s", color="#1f5fc4", label=f"E, seed {sd}")
        ax[k].set_title(s); ax[k].grid(alpha=.3)
    ax[0].set_ylabel("Object PSNR (dB)"); ax[0].legend(fontsize=7.5)
    fig.suptitle("Absolute object PSNR per layer (display resolution), A vs E"); fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_abs_psnr_obj.png"), dpi=200); plt.close(fig)
    # per-scene change E - A
    base = {"truck": "#1f77b4", "train": "#ff7f0e", "playroom": "#2ca02c", "drjohnson": "#d62728"}
    shade = lambda c, f: tuple(np.array(mc.to_rgb(c)) + (1 - np.array(mc.to_rgb(c))) * f)
    panels = [("psnr_thing", "Object ΔPSNR (dB)", 1), ("psnr_stuff", "Background ΔPSNR (dB)", 1), ("lpips_thing", "Object ΔLPIPS (×100, negative = better)", 100)]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.7)); x = np.arange(4); bw = 0.068
    for k, (m, t, sc) in enumerate(panels):
        j = 0
        for s in SC:
            for sd in seeds:
                xs = x + (j - 5.5) * bw; v = [q(s, sd, l, m).med * sc for l in L]; p = [q(s, sd, l, m).p for l in L]
                ax[k].bar(xs, v, bw, color=shade(base[s], [0, 0.45, 0.7][sd]), label=f"{s} s{sd}")
                for xi, vi, pi in zip(xs, v, p):
                    if pi < .05: ax[k].text(xi, vi, "*", ha="center", va="bottom" if vi >= 0 else "top", fontsize=8)
                j += 1
        ax[k].axhline(0, color="k", lw=.8); ax[k].set_xticks(x); ax[k].set_xticklabels(L); ax[k].set_title(t, fontsize=10); ax[k].grid(axis="y", alpha=.3)
    ax[0].legend(fontsize=6.3, ncol=2)
    fig.suptitle("Per-scene change E − A (median over test views); * = p < 0.05, paired Wilcoxon"); fig.tight_layout()
    fig.savefig(os.path.join(a.out, "fig_delta_bars.png"), dpi=200); print("figures written to", a.out)

if __name__ == "__main__":
    main()
