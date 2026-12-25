"""
stream_samples.py  -  Example images of the transmission orders (one test view per scene).

For every scene (seed 0, variant E) it renders the first test view after 10 %, 25 % and 50 % of the
Gaussians have been sent in the orders seq / imp / sem, next to the ground truth, with the object PSNR
of each image. Output: <out>/samples_<scene>.png  (and samples_all.png with all scenes).
Run in Colab from the LapisGS repo root after stream_eval.py exists:
    !python stream_samples.py
"""
import os, argparse
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
import stream_eval as se

@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--variant", default="E")
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.10, 0.25, 0.50])
    ap.add_argument("--view", type=int, default=0, help="index of the test view")
    ap.add_argument("--out", default=f"{se.DRIVE}/stream_eval/samples")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    font = ImageFont.load_default()
    rows_all = []
    for ds, sc in se.SCENES:
        P = se.paths(sc, a.seed, a.variant)
        sort_index = np.load(P["buckets"] + "/sort_index.npy"); M = len(sort_index)
        sizes, _ = se.layer_sizes(P["buckets"], M); N = sum(sizes)
        I_raw, _ = se.importance(P["buckets"], M)
        lab, _, _ = se.labels_for(sc, a.seed, M)
        orig = sort_index[:N]
        I_row = I_raw[orig] if I_raw is not None else -np.arange(N, dtype=np.float64)
        thing_row = np.isin(lab[orig], se.THINGS)
        mono = [float((np.diff(I_row[thing_row == t]) <= 1e-12).mean()) for t in (True, False)]
        if min(mono) < 0.999: I_row = -np.arange(N, dtype=np.float64)
        layer_of = np.repeat(np.arange(len(sizes)), sizes)
        orders = se.build_orders(layer_of, I_row, thing_row, sizes, 0.10, keep={"seq", "imp", "sem"})
        g, scene = se.load_scene(P["l3"], ds, sc)
        cam = scene.getTestCameras()[a.view]
        gt = cam.original_image[:3].cuda()
        labimg = torch.from_numpy(np.array(Image.open(f"{se.DRIVE}/semantic/{ds}_{sc}/{cam.image_name}.png"))).long().cuda()
        if labimg.shape != gt.shape[1:]:
            labimg = torch.nn.functional.interpolate(labimg[None, None].float(), size=gt.shape[1:], mode="nearest")[0, 0].long()
        m_th = torch.isin(labimg, torch.from_numpy(se.THINGS).cuda())
        op0 = g._opacity.data.clone(); bg = torch.zeros(3, device="cuda")
        H, W = gt.shape[1:]; s = 320 / W; tw, th = 320, int(H * s)
        to_img = lambda x: Image.fromarray((x.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).resize((tw, th))
        def psnr(x, m): return (10 * torch.log10(1.0 / ((x - gt) ** 2).mean(0)[m].mean())).item()
        grid = Image.new("RGB", (tw * (len(a.budgets) + 1) + 70, th * 3 + 40), "white"); d = ImageDraw.Draw(grid)
        for j, b in enumerate(a.budgets):
            d.text((70 + tw * j + 5, 5), f"{int(b * 100)} % sent", fill="black", font=font)
        d.text((70 + tw * len(a.budgets) + 5, 5), "ground truth", fill="black", font=font)
        for i, o in enumerate(["seq", "imp", "sem"]):
            d.text((5, 25 + th * i + th // 2), o, fill="black", font=font)
            perm = torch.from_numpy(orders[o]).cuda()
            for j, b in enumerate(a.budgets):
                g._opacity.data.copy_(op0); off = torch.ones(N, dtype=torch.bool, device="cuda")
                off[perm[: int(round(b * N))]] = False; g._opacity.data[off] = -50.0
                img = se.render(cam, g, se.PIPE, bg)["render"].clamp(0, 1)
                grid.paste(to_img(img), (70 + tw * j, 20 + th * i))
                d.text((70 + tw * j + 5, 20 + th * i + 5), f"object {psnr(img, m_th):.1f} dB | whole {psnr(img, torch.ones_like(m_th)):.1f} dB",
                       fill="yellow", font=font)
            grid.paste(to_img(gt), (70 + tw * len(a.budgets), 20 + th * i))
        g._opacity.data.copy_(op0)
        grid.save(f"{a.out}/samples_{sc}.png"); rows_all.append(grid); print("saved", sc, cam.image_name, flush=True)
        del g, scene; torch.cuda.empty_cache()
    Wm = max(r.width for r in rows_all); out = Image.new("RGB", (Wm, sum(r.height for r in rows_all)), "white"); y = 0
    for r in rows_all: out.paste(r, (0, y)); y += r.height
    out.save(f"{a.out}/samples_all.png"); print("saved", f"{a.out}/samples_all.png")

if __name__ == "__main__":
    main()
