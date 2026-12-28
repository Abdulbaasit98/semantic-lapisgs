"""Explanatory figures for the SALS slides (real data where marked).

fig_ex_vote.png        : how one Gaussian gets its label (illustrative numbers)
fig_ex_layers_share.png: REAL share of object Gaussians in L0..L3, model A vs E (mean of 12 runs, stream meta files)
fig_ex_sendtime.png    : send time tau = t / W on a queue, w = 1, 8, sem (illustrative queue)
fig_ex_delivered.png   : REAL truck layer sizes and object shares -> share of all object Gaussians delivered vs data,
                         for the layer order and w = 1, 2, 8, sem (objects assumed evenly spread inside each layer)
fig_ex_knob_truck.png  : REAL truck, model E, mean of 3 seeds: object and whole PSNR vs data for seq, w = 1, 2, 8, sem
fig_ex_autow_truck.png : REAL choice of w for truck from the other three scenes (pooled 5-50 % means)
"""
import os, json, glob
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "results", "streaming", "data")
OUT = os.path.join(HERE, "explain")
os.makedirs(OUT, exist_ok=True)
OR, GR, NV, LV, RED, GRN = "#D9661F", "#A6A6A6", "#2E2A5C", "#9C95CF", "#C0392B", "#1E7B45"
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.titleweight": "bold", "axes.titlesize": 17})
def save(f, name):
    f.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", facecolor="white"); plt.close(f)

# ---------------------------------------------------------------- 1 vote (illustrative)
f, ax = plt.subplots(figsize=(13, 4.6))
photos = ["photo 1", "photo 2", "photo 3", "photo 4", "photo 5\n(Gaussian partly hidden)"]
cls = ["car", "car", "car", "car", "road"]; a = [0.9, 0.8, 0.7, 0.6, 0.2]
cols = [OR if c == "car" else GR for c in cls]
ax.barh(range(5), a, color=cols, height=0.62)
for k, (c, v) in enumerate(zip(cls, a)):
    ax.text(v + 0.02, k, f"votes '{c}' with weight {v}", va="center", fontsize=14)
ax.set_yticks(range(5)); ax.set_yticklabels(photos); ax.invert_yaxis(); ax.set_xlim(0, 2.35)
ax.set_xlabel("vote weight a = how visible the Gaussian is in that photo")
ax.set_title("Each photo votes for the class under the Gaussian's centre")
ax.text(1.62, 2.0, "car  = 0.9+0.8+0.7+0.6 = 3.0\nroad = 0.2\n\nlabel = car  → object (o = 1)\nq = 3.0 / 3.2 = 0.94",
        fontsize=15, va="center", bbox=dict(boxstyle="round,pad=0.5", fc="#EEECF6", ec=LV))
save(f, "fig_ex_vote.png")

# ---------------------------------------------------------------- 2 real object share per layer, A vs E
sh = {"A": [], "E": []}
for p in sorted(glob.glob(os.path.join(DATA, "stream_w", "meta", "stream_meta_*_w.json"))):
    m = json.load(open(p))
    for v in ("A", "E"): sh[v].append(m[v]["thing_share_per_layer"])
A = np.mean(sh["A"], 0) * 100; E = np.mean(sh["E"], 0) * 100
f, ax = plt.subplots(figsize=(10, 4.8)); x = np.arange(4)
ax.bar(x - 0.2, A, 0.38, color=GR, label="A (LapisGS)"); ax.bar(x + 0.2, E, 0.38, color=OR, label="E (ω = 0.5 for objects)")
for i in range(4):
    ax.text(x[i] - 0.2, A[i] + 0.6, f"{A[i]:.1f}%", ha="center", fontsize=13)
    ax.text(x[i] + 0.2, E[i] + 0.6, f"{E[i]:.1f}%", ha="center", fontsize=13, color=OR, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(["L0\n1/8-size images", "L1\n1/4 size", "L2\n1/2 size", "L3\nfull size"])
ax.set_ylabel("object Gaussians in the layer (%)"); ax.set_ylim(0, max(A.max(), E.max()) + 8)
ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02)); ax.set_ylim(0, max(A.max(), E.max()) + 14); ax.set_title("Real data: E moves object detail out of the blurry L0")
ax.text(0, -0.30, f"Mean of 12 runs (4 scenes × 3 seeds). Every layer has the same number of Gaussians.", transform=ax.transAxes, fontsize=11.5, color="#666")
save(f, "fig_ex_layers_share.png")
print("object share A:", A.round(1), "E:", E.round(1))

# ---------------------------------------------------------------- 3 send order as slots (illustrative queue)
t = np.arange(8) / 8; obj = np.array([0, 1, 0, 0, 0, 0, 1, 1], bool); names = list("ABCDEFGH")
rows = [("queue (w = 1)", 1), ("w = 2", 2), ("w = 8", 8), ("sem (w = ∞)", None)]
f, ax = plt.subplots(figsize=(13, 5.6))
for r, (lab, w) in enumerate(rows):
    y = 3 - r
    tau = np.where(obj, -1 + t, t) if w is None else np.where(obj, t / w, t)
    order = np.lexsort((np.arange(8), tau))
    for slot, i in enumerate(order):
        c = OR if obj[i] else GR
        ax.add_patch(plt.Rectangle((slot, y - 0.32), 0.9, 0.64, color=c))
        ax.text(slot + 0.45, y + 0.05, names[i], ha="center", va="center", fontsize=17, color="white", fontweight="bold")
        tv = "≈0" if (w is None and obj[i]) else f"{tau[i]:.3f}".rstrip("0").rstrip(".") if tau[i] > 0 else "0"
        ax.text(slot + 0.45, y - 0.45, (f"τ{tv}" if tv == "≈0" else f"τ={tv}"), ha="center", va="top", fontsize=10.5, color="#444")
    nobj = obj[order[:4]].sum()
    ax.text(-0.25, y, lab, ha="right", va="center", fontsize=15, fontweight="bold", color=NV)
    ax.text(8.15, y, f"{nobj} of 3 objects\nin the first half", va="center", fontsize=13, color=OR if nobj == 3 else "#444", fontweight="bold" if nobj == 3 else None)
ax.axvline(3.95, color=NV, ls=":", lw=2); ax.text(3.95, 3.62, "half of the data", ha="center", fontsize=12.5, color=NV)
ax.set_xlim(-2.6, 10.3); ax.set_ylim(-0.95, 3.85); ax.axis("off")
ax.annotate("", xy=(7.9, -0.85), xytext=(0, -0.85), arrowprops=dict(arrowstyle="->", color="#666"))
ax.text(3.95, -0.93, "sent first  →  sent last", ha="center", va="top", fontsize=12, color="#666")
ax.set_title("Send order after the base: τ = t / W  (W = w for objects, 1 for background)")
save(f, "fig_ex_sendtime.png")

# ---------------------------------------------------------------- 4 real truck layer stats -> share of objects delivered
m = json.load(open(os.path.join(DATA, "stream_w", "meta", "stream_meta_truck_s0_w.json")))["E"]
sizes = np.array(m["sizes"]); share = np.array(m["thing_share_per_layer"]); M = sizes.sum()
rng = np.random.default_rng(0)
lay = np.repeat(np.arange(4), sizes); isobj = np.concatenate([rng.random(n) < s for n, s in zip(sizes, share)])
idx = np.arange(M); start = np.concatenate([[0], np.cumsum(sizes)[:-1]])
pos_in = idx - start[lay]; base = pos_in < np.round(0.1 * sizes[lay])
rest = idx[~base]; tq = np.arange(len(rest)) / len(rest)
def order(w):
    if w == "seq": return idx
    if w == "sem": key = np.where(isobj[rest], tq - 1, tq)
    else: key = np.where(isobj[rest], tq / w, tq)
    return np.concatenate([idx[base], rest[np.argsort(key, kind="stable")]])
b = np.linspace(0, 1, 101); tot = isobj.sum()
f, ax = plt.subplots(figsize=(10.5, 5.2))
for w, col, lab, lw in (("seq", GR, "LapisGS layer order", 2.4), (1, LV, "w = 1 (base + importance)", 2), (2, "#7E76B8", "w = 2", 2),
                        (8, OR, "w = 8 (SALS for truck)", 3), ("sem", NV, "sem (w = ∞)", 2)):
    o = order(w); cum = np.cumsum(isobj[o]) / tot
    yy = cum[np.clip((b * M).astype(int) - 1, 0, M - 1)] * 100; yy[0] = 0
    ax.plot(b * 100, yy, color=col, lw=lw, ls="--" if w == "seq" else "-", label=lab)
    if w in ("seq", 8):
        v = yy[25]; ax.annotate(f"{v:.0f}% of objects", (25, v), xytext=(30, v - 12 if w == "seq" else v + 5), fontsize=13, color=col,
                               arrowprops=dict(arrowstyle="->", color=col))
ax.axvline(25, color="#ccc", lw=1); ax.text(25, 102, "25% of data (= L0 in LapisGS)", ha="center", fontsize=11.5, color="#555")
ax.set_xlabel("data received (%)"); ax.set_ylabel("object Gaussians received (%)"); ax.set_xlim(0, 100); ax.set_ylim(0, 108)
ax.legend(frameon=False, loc="lower right", fontsize=12.5); ax.set_title("Truck: how fast the object Gaussians arrive")
ax.text(0, -0.2, f"Real truck model E (seed 0): {M:,} Gaussians, object share per layer {', '.join(f'{s*100:.0f}%' for s in share)}; objects assumed evenly spread inside a layer.",
        transform=ax.transAxes, fontsize=10.5, color="#666")
save(f, "fig_ex_delivered.png")

# ---------------------------------------------------------------- 5 real truck curves: w as a knob
rows = []
for s in range(3):
    d = pd.concat([pd.read_csv(os.path.join(DATA, "stream_data", f"stream_truck_s{s}.csv"), dtype={"view": str}),
                   pd.read_csv(os.path.join(DATA, "stream_w", f"stream_truck_s{s}_w.csv"), dtype={"view": str})])
    d = d[(d.variant == "E") & d.metric.isin(["psnr_thing", "psnr_whole"])]
    g = d.groupby(["order", "budget", "metric"]).value.mean().reset_index(); g["seed"] = s; rows.append(g)
C = pd.concat(rows).groupby(["order", "metric", "budget"]).value.mean()
f, axs = plt.subplots(1, 2, figsize=(14, 5))
for ax, met, tt in ((axs[0], "psnr_thing", "Object PSNR (the truck)"), (axs[1], "psnr_whole", "Whole-image PSNR")):
    for o, col, lab, lw in (("seq", GR, "layer order", 2.2), ("imp", LV, "w = 1", 2), ("w2", "#7E76B8", "w = 2", 2), ("w8", OR, "w = 8 (chosen)", 3), ("sem", NV, "sem (w = ∞)", 2)):
        c = C[o][met]; c = c[c.index <= 0.5]
        ax.plot(c.index * 100, c.values, color=col, lw=lw, ls="--" if o == "seq" else "-", label=lab, marker="o", ms=3)
    ax.set_title(tt); ax.set_xlabel("data received (%)"); ax.set_ylabel("PSNR (dB)"); ax.grid(axis="y", color="#eee"); ax.set_xticks([5, 10, 20, 30, 40, 50])
axs[0].legend(frameon=False, loc="lower right", fontsize=12.5)
f.text(0.5, -0.04, "layer order = final model E sent L0, L1, … with unsent Gaussians hidden; all orders use the same model and data size.", ha="center", fontsize=11.5, color="#666")
f.suptitle("Real truck (model E, mean of 3 seeds): bigger w = sharper truck, a little less of the rest", fontsize=16, fontweight="bold", y=1.02)
save(f, "fig_ex_knob_truck.png")

# ---------------------------------------------------------------- 6 real automatic choice for truck
w = ["1", "2", "4", "8", "∞ (sem)"]; q = [20.19, 20.35, 20.53, 20.62, 20.60]; ok = [True, True, True, True, False]
f, ax = plt.subplots(figsize=(11, 4.8))
bars = ax.bar(w, q, color=[OR if (k == 3) else (GR if o else "#E6B0AA") for k, o in enumerate(ok)], width=0.6)
for k, (v, o) in enumerate(zip(q, ok)):
    ax.text(k, v + 0.03, f"{v:.2f}", ha="center", fontsize=14, fontweight="bold" if k == 3 else None)
    ax.text(k, 19.80, "✔ whole ≥\nLapisGS" if o else "✘ playroom:\n20.36 < 20.67", ha="center", va="bottom", fontsize=12, color="white" if k == 3 else (GRN if o else RED), fontweight="bold")
ax.set_ylim(19.75, 20.8); ax.set_ylabel("object PSNR, mean 5–50% (dB)"); ax.set_xlabel("w")
ax.annotate("chosen: w* = 8", (3, 20.62), xytext=(1.6, 20.72), fontsize=15, color=OR, fontweight="bold", arrowprops=dict(arrowstyle="->", color=OR))
ax.set_title("Choosing w for truck, using only train, playroom and drjohnson")
save(f, "fig_ex_autow_truck.png")
print("saved to", OUT)
