import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "streaming"))  # paths below are relative to results/streaming
"""Red-box figures: places a box where sem gains most over seq at 25 % (seed 0) and labels each panel with the CSV values.
Input: samples/all_{A,E}.png from scripts/stream_samples.py. Output: figures/sals_redbox_{grid,zoom}_{A,E}.png"""
"""Red-box focus figures from samples_all_{A,E}.png.
Labels are re-written from the official stream_eval CSV (view 0, seed 0).
The red box marks, per scene, the area where sem improves most over seq at 25 % sent."""
import sys, numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont

SC = [("truck", 178), ("train", 178), ("playroom", 210), ("drjohnson", 210)]
VIEW = {"truck": "1", "train": "1", "playroom": "DSC05572", "drjohnson": "IMG_6292"}
ORD = ["seq", "imp", "sem"]; BUD = [0.10, 0.25, 0.50]
TW, X0 = 320, 70
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
FB = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
RED = (230, 20, 20)

def vals(sc, v):
    d = pd.read_csv(f"data/stream_data/stream_{sc}_s0.csv", dtype={"view": str})
    d = d[(d.variant == v) & (d.view.str.lstrip("0") == VIEW[sc].lstrip("0"))]
    return {(o, b, m): d[(d.order == o) & (d.budget == b) & (d.metric == f"psnr_{m}")].value.iloc[0]
            for o in ORD for b in BUD for m in ("thing", "whole")}

def best_box(seq, sem, gt, bw, bh):
    gain = np.abs(seq - gt).mean(2) - np.abs(sem - gt).mean(2)
    gain[:22] = -1e3                                  # keep clear of the label strip
    S = np.pad(gain.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    H, W = gain.shape
    sums = S[bh:, bw:] - S[:-bh, bw:] - S[bh:, :-bw] + S[:-bh, :-bw]
    y, x = np.unravel_index(np.argmax(sums), sums.shape)
    return x, y

def main(v):
    big = Image.open(f"samples/all_{v}.png").convert("RGB")
    a = np.asarray(big).astype(np.float32)
    out_rows, zoom_rows = [], []
    y0 = 20
    for sc, th in SC:
        tile = lambda i, j: a[y0 + th * i: y0 + th * (i + 1), X0 + TW * j: X0 + TW * (j + 1)]
        gt = tile(0, 3)
        bw, bh = (96, 64) if th == 178 else (100, 76)
        bx, by = best_box(tile(0, 1), tile(2, 1), gt, bw, bh)
        V = vals(sc, v)
        # ---- grid with red boxes ----------------------------------------------------------
        g = Image.new("RGB", (X0 + TW * 4, th * 3 + 22), "white"); d = ImageDraw.Draw(g)
        for j, b in enumerate(BUD):
            d.text((X0 + TW * j + 4, 3), f"{int(b * 100)} % sent", fill="black", font=FB)
        d.text((X0 + TW * 3 + 4, 3), f"ground truth ({sc})", fill="black", font=FB)
        for i, o in enumerate(ORD):
            d.text((6, 22 + th * i + th // 2 - 8), o, fill="black", font=FB)
            for j in range(4):
                t = Image.fromarray(tile(i, j).astype(np.uint8)); td = ImageDraw.Draw(t, "RGBA")
                if j < 3:
                    td.rectangle([0, 0, TW, 17], fill=(0, 0, 0, 255))      # cover old (wrong) label
                    b = BUD[j]
                    td.text((4, 2), f"object {V[(o, b, 'thing')]:.1f} dB | whole {V[(o, b, 'whole')]:.1f} dB",
                            fill="white", font=F)
                td.rectangle([bx, by, bx + bw, by + bh], outline=RED, width=3)
                g.paste(t, (X0 + TW * j, 22 + th * i))
        out_rows.append(g)
        # ---- zoom of the red box at 25 % ---------------------------------------------------
        s = 3; zw, zh = bw * s, bh * s
        z = Image.new("RGB", (X0 + 40 + (zw + 8) * 4, zh + 26), "white"); d = ImageDraw.Draw(z)
        d.text((6, 26 + zh // 2 - 8), sc, fill="black", font=FB)
        for k, (name, crop) in enumerate([(f"seq | object {V[('seq', 0.25, 'thing')]:.1f} dB", tile(0, 1)),
                                          (f"imp | object {V[('imp', 0.25, 'thing')]:.1f} dB", tile(1, 1)),
                                          (f"sem | object {V[('sem', 0.25, 'thing')]:.1f} dB", tile(2, 1)),
                                          ("ground truth", gt)]):
            c = Image.fromarray(crop[by:by + bh, bx:bx + bw].astype(np.uint8)).resize((zw, zh), Image.LANCZOS)
            cd = ImageDraw.Draw(c); cd.rectangle([0, 0, zw - 1, zh - 1], outline=RED, width=4)
            x = X0 + 40 + (zw + 8) * k
            z.paste(c, (x, 24)); d.text((x + 2, 4), name, fill="black", font=FB)
        zoom_rows.append(z)
        print(v, sc, "box", bx, by, bw, bh)
        y0 += th * 3 + 40
    for rows, name in ((out_rows, "grid"), (zoom_rows, "zoom")):
        W = max(r.width for r in rows); H = sum(r.height + 14 for r in rows)
        o = Image.new("RGB", (W, H), "white"); y = 0
        for r in rows: o.paste(r, (0, y)); y += r.height + 14
        o.save(f"../../figures/sals_redbox_{name}_{v}.png")

for v in sys.argv[1:] or ["A", "E"]:
    main(v)
