import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "streaming"))  # paths below are relative to results/streaming
"""Figures of the SALS re-presentation.

fig_sals_object_curve.png : object PSNR vs data received (mean of 12 runs):
                            SALS (model E, w chosen leave-one-scene-out), the layer order on the final model E,
                            and the real LapisGS stage models (values from tables/layer_by_layer_vs_lapisgs.md).
fig_sals_tradeoff.png     : per scene, object vs whole PSNR averaged over budgets 5-50 % (pooled over views and seeds)
                            for w = 1, 2, 4, 8, inf on model E; dashed = LapisGS order (A-seq); star = w chosen from the other 3 scenes.
"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SC = ["truck", "train", "playroom", "drjohnson"]
LOSO = {"truck": "w8", "train": "w8", "playroom": "sem", "drjohnson": "w8"}   # output of autow_loso.py
LAPIS_L = [17.36, 20.93, 23.92, 24.92]                                        # LapisGS L0..L3 object PSNR (layer_by_layer.py)
OR, GR, LV, NV = "#D9661F", "#8C8C8C", "#9C95CF", "#2E2A5C"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})

def load(sc, s):
    d = pd.concat([pd.read_csv(f"data/stream_data/stream_{sc}_s{s}.csv", dtype={"view": str}),
                   pd.read_csv(f"data/stream_w/stream_{sc}_s{s}_w.csv", dtype={"view": str})])
    return d[d.metric.isin(["psnr_thing", "psnr_whole"])]

runs, pooled = [], []
for sc in SC:
    for s in range(3):
        d = load(sc, s)
        for o, name in ((LOSO[sc], "SALS"), ("seq", "Eseq")):
            g = d[(d.variant == "E") & (d.order == o)].groupby(["budget", "metric"]).value.mean().reset_index()
            g["m"], g["scene"], g["seed"] = name, sc, s; runs.append(g)
        p = d[(d.budget >= 0.05) & (d.budget <= 0.5)].copy(); p["scene"] = sc; pooled.append(p)
C = pd.concat(runs).groupby(["m", "metric", "budget"]).value.mean()

f, ax = plt.subplots(figsize=(8.6, 4.6))
ax.axvspan(0, 50, color="#EEECF6", zorder=0); ax.text(27.5, 25.6, "slow network (5–50%)", ha="center", color=NV, fontsize=12)
for name, col, lab, lw in (("SALS", OR, "SALS (E + auto-w)", 2.6), ("Eseq", LV, "layer order on final model E (masked)", 2)):
    c = C[name]["psnr_thing"]; ax.plot(c.index * 100, c.values, color=col, lw=lw, marker="o" if name == "SALS" else None, ms=4, label=lab)
ax.plot([25, 50, 75, 100], LAPIS_L, color=GR, ls="--", lw=1.8, marker="s", ms=9, label="LapisGS stage models (L0…L3)")
ax.set_xlabel("data received (%)"); ax.set_ylabel("object PSNR (dB)"); ax.set_xlim(0, 102); ax.set_ylim(13, 26.3)
ax.set_xticks([5, 25, 50, 75, 100]); ax.grid(axis="y", color="#ddd"); ax.legend(frameon=False, loc="lower right", fontsize=11.5)
f.tight_layout(); f.savefig("fig_sals_object_curve.png", dpi=200); plt.close(f)

P = pd.concat(pooled).groupby(["scene", "variant", "order", "metric"]).value.mean()
WS = [("imp", "1"), ("w2", "2"), ("w4", "4"), ("w8", "8"), ("sem", "∞")]
f, axs = plt.subplots(1, 4, figsize=(13, 3.6), constrained_layout=True)
for ax, sc in zip(axs, SC):
    xs = [P[(sc, "E", o, "psnr_whole")] for o, _ in WS]; ys = [P[(sc, "E", o, "psnr_thing")] for o, _ in WS]
    ax.axvline(P[(sc, "A", "seq", "psnr_whole")], color=GR, ls="--", lw=1.5)
    ax.plot(xs, ys, color=NV, marker="o", lw=1.8)
    for (o, lab), x, y in zip(WS, xs, ys): ax.annotate(f"w={lab}", (x, y), textcoords="offset points", xytext=(4, -13), fontsize=10)
    k = [o for o, _ in WS].index(LOSO[sc]); ax.plot(xs[k], ys[k], marker="*", ms=20, color=OR, zorder=5)
    ax.set_title(f"{sc}  (chosen w = {WS[k][1]})", fontsize=12.5, color=NV); ax.set_xlabel("whole PSNR, 5–50% (dB)", fontsize=11); ax.grid(color="#eee")
axs[0].set_ylabel("object PSNR, 5–50% (dB)", fontsize=11)
f.savefig("fig_sals_tradeoff.png", dpi=200); plt.close(f)
print("saved fig_sals_object_curve.png, fig_sals_tradeoff.png")
