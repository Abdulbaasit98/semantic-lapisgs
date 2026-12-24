"""
stream_eval.py  -  Quality versus transmitted bytes for different TRANSMISSION ORDERS.

No training. For every scene x seed x variant (A, E) it takes the final cumulative model
(L0+L1+L2+L3, i.e. the trained L3 checkpoint) and sends its Gaussians in three orders:

  seq : LapisGS order  - L0, then L1, then L2, then L3 (rows of the L3 checkpoint as stored)
  imp : base first     - the most important BASE share of EVERY layer, then the rest in layer order
  sem : semantic       - the same base, then the remaining OBJECT (thing) Gaussians, then the rest
  w2, w4, w8, w4c      - the same base, then send time tau = t / W (W = w for objects, 1 for background;
                         t = position in the imp order of the rest); w = 1 is imp, w = infinity is sem
  wt2, wt3             - the same base, then tau = t^p for objects (p = 2, 3), tau = t for background

At every budget (5 %, 10 %, ... 100 % of the Gaussians) only the Gaussians sent so far are
rendered (the others get opacity 0), at display resolution, and PSNR / LPIPS are measured inside
the object mask, the background mask and the whole image, for every test view.
A black frame (nothing received yet) is also measured once per view.

Output: <out>/stream_<scene>_s<seed>.csv  with columns
        variant, order, budget, view, metric, value
and <out>/stream_meta_<scene>_s<seed>.json (layer sizes, object shares, sanity checks).

Run in Colab from the LapisGS repo root (same setup as eval_absolute.py):
    !python stream_eval.py --scenes truck --seeds 0          # first test
    !python stream_eval.py                                   # everything
    !python stream_eval.py --orders w2 w4 w8 w4c --suffix _w # weighted orders (thesis runs)
    !python stream_eval.py --variants E --orders wt2 wt3 --suffix _wt
"""
import os, json, argparse, csv, glob, time
import numpy as np, torch
from PIL import Image
from argparse import Namespace
from plyfile import PlyData
import lpips
from scene import Scene, GaussianModel
from gaussian_renderer import render

ROOT = "/content/drive/MyDrive/thesis_runs"
DRIVE = f"{ROOT}/multi"
IT = 30000
SCENES = [("tandt", "truck"), ("tandt", "train"), ("db", "playroom"), ("db", "drjohnson")]
STUFF = [0,1,2,3,4,5,6,9,11,13,16,17,21,25,26,28,29,34,40,46,48,51,52,54,59,60,61,63,68,77,
         79,84,91,94,96,99,100,101,105,106,109,113,114,117,122,128,131,140,141,145]
THINGS = np.array([i for i in range(150) if i not in STUFF])
MIN_PIX = 50
BUDGETS = [round(0.05 * k, 2) for k in range(1, 21)]          # 0.05 ... 1.00
WEIGHTS = {"w2": 2.0, "w4": 4.0, "w8": 8.0, "w4c": 4.0}   # c = confidence-weighted
ORDERS = None
TIMEW = {"wt2": 2.0, "wt3": 3.0}
SUFFIX = ""
PIPE = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=False)

PREREG = """PRE-REGISTRATION  (written before the first streaming run; do not edit)
Experiment: transmission order of the Gaussians of the final LapisGS model (no retraining).
Orders: seq (L0,L1,L2,L3), imp (base share of every layer first, then layer order),
        sem (same base, then remaining object Gaussians, then the rest). Base share = {base}.
Budgets: 5 %..100 % of the Gaussians in steps of 5 %. Display resolution, object/background masks.
Overall score: mean over the 20 budgets of the per-view metric (area under the curve).
Prediction 1 (main): object PSNR AUC of sem > seq, p < 0.05 (paired Wilcoxon over test views),
                     in at least 3 of 4 scenes, for variant E, in every seed.
Prediction 2: whole-image PSNR AUC of sem >= seq - 0.05 dB on average (no large whole-image loss).
Prediction 3: background PSNR AUC of sem < seq (objects gain, background pays).
All results are reported whatever their sign.
Written: {when}
"""

PREREG_W = """PRE-REGISTRATION, weighted transmission orders (written before these runs; do not edit)
Orders {orders}: after the same base, an object Gaussian is sent w times earlier than in the imp order
(w = 2, 4, 8; w4c: w_i = 1 + 3 q_i with the label confidence q_i). w = 1 is imp, w = infinity is sem.
Prediction 1: object PSNR AUC rises and background PSNR AUC falls monotonically from imp to w2, w4, w8, sem.
Prediction 2: a finite w (w2 or w4) has a higher whole-image PSNR AUC than sem in at least 3 of 4 scenes.
Prediction 3: w4c loses less background than w4 for a similar object gain.
All results are reported whatever their sign. Written: {when}
"""

def find(pattern, need=None):
    hits = sorted(glob.glob(pattern, recursive=True))
    if need: hits = [h for h in hits if os.path.exists(os.path.join(h, need))]
    return hits[-1] if hits else None

def paths(sc, seed, V):
    l3 = find(f"{ROOT}/**/{sc}/s{seed}/{V}/L3_res1", f"point_cloud/iteration_{IT}/point_cloud.ply")
    l0 = find(f"{ROOT}/**/{sc}/s{seed}/{V}/L0_res8", f"point_cloud/iteration_{IT}/point_cloud.ply")
    if not l3 or not l0: return None
    vdir = os.path.dirname(l3)
    buckets = vdir + "/buckets" if os.path.exists(vdir + "/buckets/sort_index.npy") else \
        find(f"{ROOT}/**/{sc}/s{seed}/{V}/buckets", "sort_index.npy")
    return dict(l3=l3, l0=l0, buckets=buckets)

def labels_for(sc, seed, n_full):
    """label.npy of the full model of this scene and seed (length must match the full model)."""
    for f in sorted(glob.glob(f"{ROOT}/**/{sc}/s{seed}/semantic/label.npy", recursive=True)):
        lab = np.load(f)
        if lab.shape[0] == n_full:
            cf = os.path.join(os.path.dirname(f), "conf.npy")
            conf = np.load(cf) if os.path.exists(cf) else None
            return lab, f, (conf if conf is not None and len(conf) == n_full else None)
    raise RuntimeError(f"no label.npy with {n_full} entries for {sc} s{seed}")

def ply_count(path):
    with open(path, "rb") as f: head = f.read(4000).decode("latin1")
    return int(head.split("element vertex ")[1].split()[0])

def layer_sizes(bdir, M):
    if os.path.exists(f"{bdir}/score_config.json"):
        return json.load(open(f"{bdir}/score_config.json"))["sizes"], "score_config.json"
    ls = [f"{bdir}/layer_{k}.ply" for k in range(4)]
    if all(os.path.exists(x) for x in ls):
        return [ply_count(x) for x in ls], "layer_k.ply headers"
    base, rem = divmod(M, 4)                     # same rule as score_sort_partition_mod.py
    return [base + 1] * rem + [base] * (4 - rem), "equal split of M"

def importance(bdir, M):
    """LightGaussian importance I in ORIGINAL (full-model) order, or None (then the stored row order is used)."""
    if os.path.exists(f"{bdir}/I_raw.npy"):
        v = np.load(f"{bdir}/I_raw.npy")
        if len(v) == M: return v.astype(np.float64), "I_raw.npy"
    if os.path.exists(f"{bdir}/imp_score.npz"):
        z = np.load(f"{bdir}/imp_score.npz")
        for k in z.files:
            if z[k].reshape(-1).shape[0] == M: return z[k].reshape(-1).astype(np.float64), f"imp_score.npz[{k}]"
    return None, "row order (sorted score) used as importance rank"

def ply_xyz(path):
    v = PlyData.read(path)["vertex"]
    return np.stack([v["x"], v["y"], v["z"]], 1)

def load_scene(model_path, ds, sc):
    cfg = Namespace(sh_degree=3, source_path=f"./data_raw/{ds}/{sc}", model_path=model_path, images="images",
                    resolution=-1, white_background=False, data_device="cuda", eval=True,
                    depths="", train_test_exp=False)
    g = GaussianModel(3)
    s = Scene(cfg, g, load_iteration=IT, shuffle=False)
    return g, s

def build_orders(layer_of, I_row, thing_row, sizes, base, weights=None, conf_row=None, keep=None):
    """Return dict order_name -> permutation of row indices (first = sent first)."""
    N = len(layer_of); rows = np.arange(N)
    orders = {"seq": rows.copy()}                     # LapisGS: rows are stored L0 | L1 | L2 | L3
    is_base = np.zeros(N, bool)
    for k in range(len(sizes)):
        idx = rows[layer_of == k]
        nb = int(round(base * len(idx)))
        is_base[idx[np.argsort(-I_row[idx], kind="stable")[:nb]]] = True
    def by_layer_then_I(sel):                          # coarse layers first, inside a layer by importance
        idx = rows[sel]
        return idx[np.lexsort((-I_row[idx], layer_of[idx]))]
    base_part = by_layer_then_I(is_base)
    orders["imp"] = np.concatenate([base_part, by_layer_then_I(~is_base)])
    orders["sem"] = np.concatenate([base_part, by_layer_then_I(~is_base & thing_row),
                                    by_layer_then_I(~is_base & ~thing_row)])
    # weighted orders: after the base, an object Gaussian is sent w times earlier than in the imp order.
    # position t in [0,1) of the imp order is divided by w_i (w_i = w for objects, 1 for background);
    # w = 1 gives imp, w -> infinity gives sem. With confidence: w_i = 1 + (w - 1) * q_i.
    rest = by_layer_then_I(~is_base); t = np.empty(N); t[rest] = np.arange(len(rest)) / max(len(rest), 1)
    for name, w in (weights or {}).items():
        wq = conf_row if name.endswith("c") else np.ones(N)
        wi = np.where(thing_row, 1.0 + (w - 1.0) * wq, 1.0)
        orders[name] = np.concatenate([base_part, rest[np.argsort(t[rest] / wi[rest], kind="stable")]])
    for name, pw in TIMEW.items():
        tau = np.where(thing_row[rest], t[rest] ** pw, t[rest])
        orders[name] = np.concatenate([base_part, rest[np.argsort(tau, kind='stable')]])
    orders = {k: v for k, v in orders.items() if keep is None or k in keep}
    for k, o in orders.items():
        assert len(o) == N and len(np.unique(o)) == N, k
    return orders

@torch.no_grad()
def measure(img, gt, m_th, m_st, lp):
    lp_map = lp(img[None] * 2 - 1, gt[None] * 2 - 1)[0, 0]
    row = {}
    for name, m in (("whole", None), ("thing", m_th), ("stuff", m_st)):
        if m is not None and m.sum() < MIN_PIX:
            row[f"psnr_{name}"] = row[f"lpips_{name}"] = float("nan"); continue
        se = ((img - gt) ** 2).mean(0)
        mse = se.mean() if m is None else se[m].mean()
        row[f"psnr_{name}"] = (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).item()
        row[f"lpips_{name}"] = (lp_map.mean() if m is None else lp_map[m].mean()).item()
    return row

@torch.no_grad()
def run_combo(ds, sc, seed, variants, base, out, lp):
    meta = {"scene": sc, "seed": seed, "base": base}
    cams_cache = None
    rows_out = []
    for V in variants:
        P = paths(sc, seed, V)
        if P is None or P["buckets"] is None:
            print("MISSING", sc, seed, V, P, flush=True); continue
        sort_index = np.load(P["buckets"] + "/sort_index.npy")
        M = len(sort_index)
        sizes, size_src = layer_sizes(P["buckets"], M); N = sum(sizes)
        I_raw, I_src = importance(P["buckets"], M)
        lab, lab_file, conf = labels_for(sc, seed, M)
        g, scene = load_scene(P["l3"], ds, sc)
        n_l3 = g.get_xyz.shape[0]
        # ---- sanity checks: L3 rows = L0|L1|L2|L3 in sort order --------------------------------
        chk = {"n_l3": n_l3, "n_sizes": N, "sizes": sizes, "label_file": lab_file}
        assert n_l3 == N, f"{sc} s{seed} {V}: L3 has {n_l3} Gaussians, layer sizes sum to {N}"
        x0 = ply_xyz(f"{P['l0']}/point_cloud/iteration_{IT}/point_cloud.ply")
        x3 = g.get_xyz[: sizes[0]].cpu().numpy()
        chk["l0_prefix_max_dist"] = float(np.abs(x0 - x3).max()) if x0.shape == x3.shape else None
        assert chk["l0_prefix_max_dist"] is not None and chk["l0_prefix_max_dist"] < 1e-4, \
            f"{sc} s{seed} {V}: first {sizes[0]} rows of L3 are not the L0 Gaussians ({chk})"
        orig = sort_index[:N]
        I_row = I_raw[orig] if I_raw is not None else -np.arange(N, dtype=np.float64)
        thing_row = np.isin(lab[orig], THINGS)
        # within one class the variant's score is I times a constant, so I must fall along the rows
        mono = [float((np.diff(I_row[thing_row == t]) <= 1e-12).mean()) for t in (True, False)]
        if min(mono) < 0.999:
            print("  importance not consistent with stored order", mono, "-> using row rank", flush=True)
            I_row = -np.arange(N, dtype=np.float64); I_src += " (rejected, row rank used)"
        chk["sizes_from"] = size_src; chk["importance_from"] = I_src; chk["importance_monotone"] = mono
        layer_of = np.repeat(np.arange(len(sizes)), sizes)
        chk["thing_share_per_layer"] = [float(thing_row[layer_of == k].mean()) for k in range(len(sizes))]
        conf_row = conf[orig].astype(np.float64) if conf is not None else np.ones(N)
        chk["confidence_found"] = conf is not None
        if conf is not None: chk["mean_conf_objects"] = float(conf_row[thing_row].mean())
        orders = build_orders(layer_of, I_row, thing_row, sizes, base, WEIGHTS, conf_row, ORDERS)
        meta[V] = chk
        print(V, sc, seed, "object share per layer:", np.round(chk["thing_share_per_layer"], 3), flush=True)
        # ---- cameras, ground truth and masks (once per scene/seed) -----------------------------
        if cams_cache is None:
            cams_cache = []
            for cam in scene.getTestCameras():
                gt = cam.original_image[:3].cuda()
                labimg = torch.from_numpy(np.array(Image.open(
                    f"{DRIVE}/semantic/{ds}_{sc}/{cam.image_name}.png"))).long().cuda()
                if labimg.shape != gt.shape[1:]:
                    labimg = torch.nn.functional.interpolate(labimg[None, None].float(), size=gt.shape[1:],
                                                             mode="nearest")[0, 0].long()
                m_th = torch.isin(labimg, torch.from_numpy(THINGS).cuda())
                cams_cache.append((cam.image_name, gt, m_th, ~m_th))
            for name, gt, m_th, m_st in cams_cache:            # black frame = nothing received
                for k, v in measure(torch.zeros_like(gt), gt, m_th, m_st, lp).items():
                    rows_out.append(["-", "black", 0.0, name, k, v])
        cam_by_name = {c.image_name: c for c in scene.getTestCameras()}
        bg = torch.zeros(3, device="cuda")
        op0 = g._opacity.data.clone()
        done_full = None
        for oname, perm in orders.items():
            perm_t = torch.from_numpy(perm).cuda()
            for b in BUDGETS:
                if b == 1.0 and done_full is not None:      # all orders send everything at 100 %
                    rows_out.extend([V, oname] + r[2:] for r in done_full)
                    continue
                n = int(round(b * N))
                g._opacity.data.copy_(op0); off = torch.ones(N, dtype=torch.bool, device="cuda")
                off[perm_t[:n]] = False
                g._opacity.data[off] = -50.0                  # sigmoid(-50) = 0 -> not rendered
                for name, gt, m_th, m_st in cams_cache:
                    img = render(cam_by_name[name], g, PIPE, bg)["render"].clamp(0, 1)
                    for k, v in measure(img, gt, m_th, m_st, lp).items():
                        rows_out.append([V, oname, b, name, k, v])
                if b == 1.0:
                    done_full = [r for r in rows_out if r[0] == V and r[1] == oname and r[2] == 1.0]
            print(f"  {V} {oname} done {time.strftime('%H:%M:%S')}", flush=True)
        g._opacity.data.copy_(op0)
        del g, scene; torch.cuda.empty_cache()
    with open(f"{out}/stream_{sc}_s{seed}{SUFFIX}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["variant", "order", "budget", "view", "metric", "value"])
        for r in rows_out: w.writerow(r[:5] + [f"{r[5]:.6f}"])
    json.dump(meta, open(f"{out}/stream_meta_{sc}_s{seed}{SUFFIX}.json", "w"), indent=2)
    print("WROTE", f"{out}/stream_{sc}_s{seed}{SUFFIX}.csv", flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=[s for _, s in SCENES])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", default=["A", "E"])
    ap.add_argument("--base", type=float, default=0.10)
    ap.add_argument("--out", default=f"{DRIVE}/stream_eval")
    ap.add_argument("--orders", nargs="+", default=["seq", "imp", "sem"],
                    help="any of seq imp sem w2 w4 w8 w4c wt2 wt3")
    ap.add_argument("--suffix", default="", help="added to output file names, e.g. _w")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    global ORDERS, SUFFIX
    ORDERS, SUFFIX = set(a.orders), a.suffix
    pre = f"{a.out}/PREDICTIONS_STREAM.txt"
    if not os.path.exists(pre):
        open(pre, "w").write(PREREG.format(base=a.base, when=time.ctime()))
        print("pre-registration written:", pre)
    if ORDERS & set(WEIGHTS):
        pw = f"{a.out}/PREDICTIONS_STREAM_W.txt"
        if not os.path.exists(pw):
            open(pw, "w").write(PREREG_W.format(when=time.ctime(), orders=sorted(ORDERS)))
            print("pre-registration written:", pw)
    lp = lpips.LPIPS(net="vgg", spatial=True).cuda().eval()
    for ds, sc in SCENES:
        if sc not in a.scenes: continue
        for seed in a.seeds:
            if os.path.exists(f"{a.out}/stream_{sc}_s{seed}{SUFFIX}.csv"):
                print("SKIP (exists)", sc, seed); continue
            print("START", sc, seed, time.ctime(), flush=True)
            run_combo(ds, sc, seed, a.variants, a.base, a.out, lp)
    print("ALL_DONE", flush=True)

if __name__ == "__main__":
    main()
