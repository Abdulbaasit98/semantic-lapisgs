# Top-down step 3 with score modes:
#   default A: I(g)
#   viewport B: I(g) * p_eff(g)
#   semantic C/E: I(g) * w(c(g))
#   semantic_viewport D: I(g) * w(c(g)) * p_eff(g)
#   p(g) = fraction of TRAINING cameras where g is visible (count > vis_thr)
#   p_eff = p_floor + (1 - p_floor) * p
import os, json
import numpy as np
import torch
from argparse import ArgumentParser
from scene import Scene, GaussianModel
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.general_utils import safe_state
from gaussian_renderer import count_render
from prune import prune_list, calculate_v_imp_score, extract_band

def compute_visibility(scene, gaussians, pipe, background, vis_thr):
    cams = scene.getTrainCameras()
    vis = torch.zeros(gaussians.get_xyz.shape[0], device="cuda")
    for cam in cams:
        pkg = count_render(cam, gaussians, pipe, background)
        vis += (pkg["gaussians_count"].detach().float() > vis_thr).float()
    return vis / len(cams)

def run(dataset, pipe, iteration, out_dir, n_layers, v_pow, mode, p_floor, vis_thr, cw_path):
    os.makedirs(out_dir, exist_ok=True)
    with torch.no_grad():
        g = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, g, load_iteration=iteration, shuffle=False)
        bg = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0],
                          dtype=torch.float32, device="cuda")
        M = g.get_xyz.shape[0]
        _, imp_list = prune_list(g, scene, pipe, bg)
        v = calculate_v_imp_score(g, imp_list, v_pow)          # LightGaussian importance I
        np.save(os.path.join(out_dir, "I_raw.npy"), v.cpu().numpy())
        w = None
        if mode in ("semantic", "semantic_viewport"):
            w = torch.tensor(np.load(cw_path), dtype=torch.float32, device="cuda")
            assert w.shape[0] == M, f"class_weights length {w.shape[0]} != {M}"
        if mode in ("viewport", "semantic_viewport"):
            p = compute_visibility(scene, g, pipe, bg, vis_thr)
            np.save(os.path.join(out_dir, "p.npy"), p.cpu().numpy())
            v = v * (p_floor + (1.0 - p_floor) * p)
        if w is not None:
            v = v * w                                          # semantic weight
        sort_index = g.sort_gaussians(v)                       # descending score
        g.save_ply(os.path.join(out_dir, "sorted_full.ply"))
        np.save(os.path.join(out_dir, "sort_index.npy"), sort_index.cpu().numpy())
        base, rem = divmod(M, n_layers)                        # equal layer sizes
        sizes = [base + 1] * rem + [base] * (n_layers - rem)
        cur = 0
        for k, s in enumerate(sizes):
            extract_band(g, cur, cur + s).save_ply(os.path.join(out_dir, f"layer_{k}.ply"))
            cur += s
        json.dump({"mode": mode, "p_floor": p_floor, "vis_thr": vis_thr, "v_pow": v_pow,
                   "iteration": iteration, "sizes": sizes},
                  open(os.path.join(out_dir, "score_config.json"), "w"), indent=2)

if __name__ == "__main__":
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True); pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_layers", default=4, type=int)
    parser.add_argument("--v_pow", default=0.1, type=float)
    parser.add_argument("--score_mode", default="default",
                        choices=["default", "viewport", "semantic", "semantic_viewport"])
    parser.add_argument("--p_floor", default=0.1, type=float)
    parser.add_argument("--vis_thr", default=0.0, type=float)
    parser.add_argument("--class_weights", default=None, type=str)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser); safe_state(args.quiet)
    run(model.extract(args), pipeline.extract(args), args.iteration, args.out_dir,
        args.n_layers, args.v_pow, args.score_mode, args.p_floor, args.vis_thr,
        getattr(args, "class_weights", None))
