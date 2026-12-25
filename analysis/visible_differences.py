"""Mark the window inside the object where E is closest to the photo (green) and the window
where A is closest (red), and show crops with the object PSNR inside each window.

Inputs are one rendered test view of A and E at full resolution, the photo (ground truth) and
the Mask2Former segmentation of that photo (ADE20K class index per pixel, PNG).
Example:
  python analysis/visible_differences.py --gt gt.png --a A_L3.png --e E_L3.png --seg seg.png \
         --name Truck --out figures/visible_truck.png
"""
import argparse
import numpy as np, cv2
from PIL import Image
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

STUFF = [0,1,2,3,4,5,6,9,11,13,16,17,21,25,26,28,29,34,40,46,48,51,52,54,59,60,61,63,68,77,79,84,91,94,96,99,100,101,105,106,109,113,114,117,122,128,131,140,141,145]
GREEN, RED = "#1E9E4A", "#D7263D"

def load(p): return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255
def psnr(a, b, m=None):
    e = ((a - b) ** 2).mean(2); e = e[m] if (m is not None and m.sum() > 20) else e
    return 10 * np.log10(1 / max(e.mean(), 1e-10))

def window(d, th, win, sign):
    sc = cv2.boxFilter(d * th, -1, (win, win), normalize=False)
    cnt = cv2.boxFilter(th.astype(np.float64), -1, (win, win), normalize=False)
    bad = -np.inf if sign > 0 else np.inf; h2 = win // 2
    sc[cnt < 0.5 * win * win] = bad; sc[:h2, :] = sc[-h2:, :] = sc[:, :h2] = sc[:, -h2:] = bad
    y, x = np.unravel_index(np.argmax(sc) if sign > 0 else np.argmin(sc), sc.shape)
    return x - h2, y - h2

def main():
    ap = argparse.ArgumentParser()
    for k in ("gt", "a", "e", "seg", "out"): ap.add_argument("--" + k, required=True)
    ap.add_argument("--name", default="scene"); ap.add_argument("--win", type=float, default=0.16)
    a = ap.parse_args()
    G, A, E = load(a.gt), load(a.a), load(a.e); H, W = G.shape[:2]
    th = ~np.isin(cv2.resize(np.array(Image.open(a.seg)), (W, H), interpolation=cv2.INTER_NEAREST), STUFF)
    d = ((A - G) ** 2).mean(2) - ((E - G) ** 2).mean(2)      # > 0: E closer to the photo
    win = int(W * a.win); boxes = {}
    for key, sign in (("E better", 1), ("A better", -1)):
        x0, y0 = window(d, th, win, sign); sl = (slice(y0, y0 + win), slice(x0, x0 + win))
        boxes[key] = (x0, y0, psnr(A[sl], G[sl], th[sl]), psnr(E[sl], G[sl], th[sl]))
    fig = plt.figure(figsize=(14, 5)); gs = fig.add_gridspec(2, 5, width_ratios=[2.3, 0.22, 1, 1, 1], wspace=0.04, hspace=0.18)
    ax = fig.add_subplot(gs[:, 0]); ax.imshow(np.clip(E, 0, 1)); ax.axis("off")
    ax.set_title(f"{a.name}, E (ours): object PSNR A {psnr(A, G, th):.2f} → E {psnr(E, G, th):.2f} dB", fontsize=11)
    for r, (key, c) in enumerate((("E better", GREEN), ("A better", RED))):
        x0, y0, pa, pe = boxes[key]; ax.add_patch(Rectangle((x0, y0), win, win, fill=False, ec=c, lw=2.5))
        sl = (slice(y0, y0 + win), slice(x0, x0 + win))
        for k, (lab, img) in enumerate((("Photo", G), ("A (LapisGS)", A), ("E (ours)", E))):
            s = fig.add_subplot(gs[r, k + 2]); s.imshow(np.clip(img[sl], 0, 1), interpolation="nearest"); s.set_xticks([]); s.set_yticks([])
            for sp in s.spines.values(): sp.set_edgecolor(c); sp.set_linewidth(3)
            s.set_title(lab if k == 0 else f"{lab}: {pa if k == 1 else pe:.2f} dB", fontsize=9.5)
            if k == 0: s.set_ylabel("Green box:\nE closer to photo" if key == "E better" else "Red box:\nA closer to photo", color=c, fontsize=10, fontweight="bold")
    fig.savefig(a.out, dpi=170, bbox_inches="tight"); print(a.name, {k: (round(v[2], 2), round(v[3], 2)) for k, v in boxes.items()})

if __name__ == "__main__":
    main()
