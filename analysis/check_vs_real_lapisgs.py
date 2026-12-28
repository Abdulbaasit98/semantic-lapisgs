"""SALS against the real LapisGS stage models (A after L0 and L0+L1), per scene.

Prints and saves (results/streaming/tables/sals_vs_real_lapisgs.csv):
 - the smallest data share (5 % steps) at which SALS reaches the object PSNR of each stage model, mean and per seed;
 - whole-image, background and object PSNR differences at 25 % and 50 % of the data.
Usage: python analysis/check_vs_real_lapisgs.py
"""
import glob, os
import pandas as pd

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
PICK = {"truck": "w8", "train": "w8", "playroom": "sem", "drjohnson": "w8"}   # automatic w, leave-one-scene-out
KEY = {"psnr_thing": "object", "psnr_whole": "whole", "psnr_stuff": "background"}


def load(pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(R, pattern))):
        p = os.path.basename(f)[:-4].split("_")
        d = pd.read_csv(f, dtype={"view": str}); i = next(k for k, x in enumerate(p) if x in PICK)
        out.append(d.assign(scene=p[i], seed=int(p[i + 1][1:])))
    return pd.concat(out)


S = load("streaming/data/stream_*/stream_*.csv").drop_duplicates(["scene", "seed", "variant", "order", "budget", "view", "metric"])
S = S[(S.variant == "E") & (S.order == S.scene.map(PICK)) & S.metric.isin(KEY)]
S["budget"] = S.budget.round(2)
s = S.groupby(["scene", "seed", "metric", "budget"]).value.mean()
P = load("per_view/per_view_*.csv")
p = P[(P.variant == "A") & P.metric.isin(KEY)].groupby(["scene", "seed", "metric", "layer"]).value.mean()

rows = []
for sc in PICK:
    for layer, b in (("L0", .25), ("L1", .50)):
        need = lambda c, ref: float(c[c >= ref].index.min())
        cur = s[sc].xs("psnr_thing", level="metric").groupby("budget").mean()
        ref = p[sc].xs(("psnr_thing", layer), level=("metric", "layer"))
        n = need(cur, ref.mean()); per = [need(s[sc, k, "psnr_thing"], ref[k]) for k in ref.index]
        d = {f"delta_{v}_dB": round(s[sc].xs((m, b), level=("metric", "budget")).mean() - p[sc].xs((m, layer), level=("metric", "layer")).mean(), 2)
             for m, v in KEY.items()}
        rows.append({"scene": sc, "stage_model": layer, "lapisgs_data": b, "sals_needs": n, "per_seed": "/".join(f"{x:.2f}" for x in per),
                     "times_earlier": round(b / n, 2), **d})
T = pd.DataFrame(rows)
T.to_csv(os.path.join(R, "streaming", "tables", "sals_vs_real_lapisgs.csv"), index=False)
print(T.to_string(index=False))
