import os, json, numpy as np, torch
from argparse import ArgumentParser
from PIL import Image
from scene import Scene, GaussianModel
from arguments import ModelParams, PipelineParams, get_combined_args
from utils.general_utils import safe_state
from gaussian_renderer import count_render

def run(dataset, pipe, iteration, seg_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    n_cls = len(json.load(open(os.path.join(seg_dir, "id2label.json"))))
    with torch.no_grad():
        g = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, g, load_iteration=iteration, shuffle=False)
        bg = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0],
                          dtype=torch.float32, device="cuda")
        xyz = g.get_xyz; M = xyz.shape[0]
        P = torch.cat([xyz, torch.ones((M, 1), device="cuda")], 1)
        votes = torch.zeros(M * n_cls, device="cuda"); used = 0
        for cam in scene.getTrainCameras():
            f = os.path.join(seg_dir, cam.image_name + ".png")
            if not os.path.exists(f): print("missing:", f); continue
            lab = torch.from_numpy(np.array(Image.open(f))).long().cuda(); H, W = lab.shape
            imp = count_render(cam, g, pipe, bg)["important_score"].detach().float().view(-1)
            pv = P @ cam.world_view_transform; pc = P @ cam.full_proj_transform
            ndc = pc[:, :2] / (pc[:, 3:4] + 1e-7)
            xi = (((ndc[:, 0] + 1) * W - 1) * 0.5).round().long()
            yi = (((ndc[:, 1] + 1) * H - 1) * 0.5).round().long()
            ok = (imp > 0) & (pv[:, 2] > 0.01) & (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            idx = torch.nonzero(ok).squeeze(1)
            votes.index_add_(0, idx * n_cls + lab[yi[idx], xi[idx]], imp[idx]); used += 1
        votes = votes.view(M, n_cls); tot = votes.sum(1); top, label = votes.max(1)
        conf = torch.where(tot > 0, top / tot.clamp_min(1e-12), torch.zeros_like(tot))
        label[tot == 0] = 255
        np.save(os.path.join(out_dir, "label.npy"), label.cpu().numpy().astype(np.uint8))
        np.save(os.path.join(out_dir, "conf.npy"), conf.cpu().numpy().astype(np.float32))
        print(f"cameras: {used} | Gaussians: {M} | unvoted: {(tot == 0).float().mean().item():.4f}")

if __name__ == "__main__":
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True); pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=30000, type=int)
    parser.add_argument("--seg_dir", required=True); parser.add_argument("--out_dir", required=True)
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser); safe_state(args.quiet)
    run(model.extract(args), pipeline.extract(args), args.iteration, args.seg_dir, args.out_dir)
