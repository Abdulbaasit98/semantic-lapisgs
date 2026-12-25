"""
stream_analysis.py  -  Overall score (area under the quality-vs-bytes curve) of transmission orders.

Inputs
  <stream_dir>/stream_<scene>_s<seed>.csv     from scripts/stream_eval.py
  <perview_dir>/per_view_<scene>_s<seed>.csv  from scripts/eval_absolute.py (LapisGS stage models)

Curves (x = share of the Gaussians received, 5 % ... 100 %):
  lapis : LapisGS as published - the viewer shows the last COMPLETE layer model
          (black before L0 has arrived; L0 at 25 %, L1 at 50 %, L2 at 75 %, L3 at 100 %).
          Opacity updates of earlier layers are not counted as bytes (in favour of LapisGS).
  seq / imp / sem : orders of the final model, see stream_eval.py.
Overall score = mean of the per-view metric over the 20 budgets (area under the curve).

Outputs in <out>: stream_auc_per_view.csv, stream_stats.csv, stream_summary.md, stream_curves_<metric>.png
Usage:  python analysis/stream_analysis.py --stream_dir <dir> --perview_dir results/per_view --out results/stream
"""
import os, glob, argparse
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

BUDGETS = [round(0.05 * k, 2) for k in range(1, 21)]
METRICS = ["psnr_thing", "lpips_thing", "psnr_stuff", "psnr_whole", "lpips_whole"]
STAGE = [(0.25, "L0"), (0.50, "L1"), (0.75, "L2"), (1.00, "L3")]

def lapis_curve(pv, black, V):
    """per-view curve of the LapisGS stage models for variant V -> DataFrame(view, metric, budget, value)."""
    out = []
    for b in BUDGETS:
        done = [L for t, L in STAGE if t <= b + 1e-9]
        src = black if not done else pv[(pv.variant == V) & (pv.layer == done[-1])]
        out.append(src[["view", "metric", "value"]].assign(budget=b))
    return pd.concat(out)

def load(stream_dir, perview_dir):
    curves = []
    for f in sorted(glob.glob(f"{stream_dir}/stream_*_s*.csv")):
        sc, seed = os.path.basename(f)[7:-4].rsplit("_s", 1); seed = int(seed)
        d = pd.read_csv(f)
        black = d[d.order == "black"]
        d = d[d.order != "black"]
        curves.append(d.assign(scene=sc, seed=seed))
        pvf = f"{perview_dir}/per_view_{sc}_s{seed}.csv"
        if os.path.exists(pvf):
            pv = pd.read_csv(pvf)
            for V in sorted(d.variant.unique()):
                c = lapis_curve(pv, black, V)
                curves.append(c.assign(variant=V, order="lapis", scene=sc, seed=seed))
    c = pd.concat(curves, ignore_index=True)
    return c[c.metric.isin(METRICS)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream_dir", required=True)
    ap.add_argument("--perview_dir", default="results/per_view")
    ap.add_argument("--out", default="results/stream")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    c = load(a.stream_dir, a.perview_dir)
    auc = (c.groupby(["scene", "seed", "variant", "order", "view", "metric"]).value
             .agg(["mean", "count"]).reset_index().rename(columns={"mean": "auc"}))
    assert (auc["count"] == len(BUDGETS)).all(), "some curve does not have all 20 budgets"
    auc.drop(columns="count").to_csv(f"{a.out}/stream_auc_per_view.csv", index=False)
    # paired comparisons over test views
    pairs = [("E", "sem", "E", "seq"), ("E", "sem", "E", "imp"), ("E", "imp", "E", "seq"),
             ("E", "sem", "E", "lapis"), ("A", "sem", "A", "seq"), ("E", "sem", "A", "lapis")]
    rows = []
    for (sc, seed), g in auc.groupby(["scene", "seed"]):
        for v1, o1, v2, o2 in pairs:
            for m in METRICS:
                x = g[(g.variant == v1) & (g.order == o1) & (g.metric == m)].set_index("view").auc
                y = g[(g.variant == v2) & (g.order == o2) & (g.metric == m)].set_index("view").auc
                v = x.index.intersection(y.index)
                if len(v) == 0: continue
                d = (x[v] - y[v]).dropna()
                better = (d < 0) if m.startswith("lpips") else (d > 0)
                try: p = wilcoxon(d).pvalue
                except ValueError: p = float("nan")
                rows.append(dict(scene=sc, seed=seed, comparison=f"{v1}-{o1} vs {v2}-{o2}", metric=m,
                                 n=len(d), first=x[v].mean(), second=y[v].mean(), delta_median=d.median(),
                                 better=f"{better.sum()}/{len(d)}", p=p))
    st = pd.DataFrame(rows); st.to_csv(f"{a.out}/stream_stats.csv", index=False)
    # markdown summary: mean AUC per order (over views), then per scene and seed
    with open(f"{a.out}/stream_summary.md", "w") as f:
        f.write("# Overall score (mean over 20 budgets) per scene and seed\n\n")
        for m in METRICS:
            t = auc[auc.metric == m].groupby(["scene", "seed", "variant", "order"]).auc.mean().unstack(["variant", "order"])
            f.write(f"## {m}\n\n{t.round(4).to_markdown()}\n\n")
        f.write("# Paired comparisons (median of per-view AUC differences; p: Wilcoxon)\n\n")
        for comp, g in st.groupby("comparison"):
            f.write(f"## {comp}\n\n")
            g2 = g.copy(); g2["cell"] = g2.apply(lambda r: f"{r.delta_median:+.3f}{'*' if r.p < 0.05 else ''} ({r.better})", axis=1)
            f.write(g2.pivot_table(index=["scene", "seed"], columns="metric", values="cell", aggfunc="first").to_markdown() + "\n\n")
    # curves (mean over views and seeds), variant E
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    colors = {"lapis": "#7f7f7f", "seq": "#1f77b4", "imp": "#ff7f0e", "sem": "#2ca02c"}
    labels = {"lapis": "LapisGS (complete layers)", "seq": "Layer order", "imp": "Base first", "sem": "Base, objects, rest"}
    scenes = list(dict.fromkeys(c.scene))
    for m in ["psnr_thing", "psnr_whole", "psnr_stuff"]:
        fig, axs = plt.subplots(1, len(scenes), figsize=(4 * len(scenes), 3.2), squeeze=False)
        for ax, sc in zip(axs[0], scenes):
            g = c[(c.scene == sc) & (c.variant == "E") & (c.metric == m)]
            for o in ["lapis", "seq", "imp", "sem"]:
                y = g[g.order == o].groupby("budget").value.mean()
                if len(y): ax.plot(y.index * 100, y.values, label=labels[o], color=colors[o],
                                   drawstyle="steps-post" if o == "lapis" else "default", lw=1.6)
            ax.set_title(sc); ax.set_xlabel("Gaussians received (%)"); ax.grid(alpha=.3)
        axs[0][0].set_ylabel(m.replace("psnr_", "PSNR ").replace("thing", "object").replace("stuff", "background") + " (dB)")
        axs[0][-1].legend(fontsize=8, loc="lower right")
        fig.tight_layout(); fig.savefig(f"{a.out}/stream_curves_{m}.png", dpi=160); plt.close(fig)
    print("wrote", a.out)

if __name__ == "__main__":
    main()
