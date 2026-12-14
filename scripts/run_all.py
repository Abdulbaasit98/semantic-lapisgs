import os, json, subprocess, time
import numpy as np
os.chdir("/content/lapis-gs")
DRIVE = "/content/drive/MyDrive/thesis_runs/multi"
SMOKE = os.environ.get("SMOKE", "0") == "1"
ONLY = os.environ.get("ONLY", "")
IT = 300 if SMOKE else 30000
SCENES = [("tandt", "truck"), ("tandt", "train"), ("db", "playroom"), ("db", "drjohnson")]
SEEDS = [int(x) for x in os.environ.get("SEEDS_ENV", "0").split(",")]
VARIANTS = {"A": ("default", ""), "B": ("viewport", "--p_floor 0.1 --vis_thr 0"),
            "C": ("semantic", ""), "D": ("semantic_viewport", "--p_floor 0.1 --vis_thr 0")}
VARIANTS["E"] = ("semantic", "")
VARIANTS["AS"] = ("default", "")
VARIANTS["CS"] = ("semantic", "")
VARIANTS["CS4"] = ("semantic", "")
VARIANTS["W025"] = ("semantic", "")
VARIANTS["W075"] = ("semantic", "")
WF = {"E": "w_things05.npy", "CS4": "w_things4.npy", "W025": "w_things025.npy", "W075": "w_things075.npy"}
SAME = {"AS", "CS", "CS4"}
VARS = os.environ.get("VARS", "")
if VARS: VARIANTS = {k: v for k, v in VARIANTS.items() if k in VARS.split(",")}
RES = [("L0", 8), ("L1", 4), ("L2", 2), ("L3", 1)]
STUFF = [0,1,2,3,4,5,6,9,11,13,16,17,21,25,26,28,29,34,40,46,48,51,52,54,59,60,61,63,68,77,
         79,84,91,94,96,99,100,101,105,106,109,113,114,117,122,128,131,140,141,145]
THINGS = [i for i in range(150) if i not in STUFF]

def sh(cmd, env=None):
    print(">>", cmd[:150], flush=True)
    if subprocess.run(cmd, shell=True, env=env).returncode != 0:
        raise RuntimeError("XATO: " + cmd[:150])

def run_combo(ds, sc, seed):
    tag = f"{ds}_{sc}_s{seed}"
    if not SMOKE and os.path.exists(f"{DRIVE}/done/{tag}"):
        print("SKIP", tag, flush=True); return
    print("START", tag, time.ctime(), flush=True)
    env = dict(os.environ, LAPIS_SEED=str(seed))
    src = lambda r: f"./source/{ds}/{sc}/{sc}_res{r}"
    root = f"./model/{ds}/{sc}/s{seed}" + ("_smoke" if SMOKE else "")
    full = f"{root}/full"
    drv = f"{DRIVE}/models/{ds}/{sc}/s{seed}"
    if not SMOKE and os.path.exists(drv):
        print("RESTORE", drv, flush=True)
        for k_ in ["full", "semantic"] + list(VARIANTS.keys()):
            if os.path.exists(f"{drv}/{k_}"):
                subprocess.run(f"mkdir -p {root} && rsync -a --exclude 'train/' --exclude 'test/' {drv}/{k_} {root}/", shell=True)
    it = f"--iterations {IT} --save_iterations {IT} --test_iterations {IT}"
    if not os.path.exists(f"{full}/point_cloud/iteration_{IT}/point_cloud.ply"):
        sh(f"python train.py -s {src(1)} -m {full} --data_device cuda --lambda_dssim 0.2 {it} --eval", env)
    seg = f"./semantic/{ds}_{sc}"
    if not os.path.exists(f"{seg}/id2label.json"):
        sh(f"python seg_images.py --images {src(1)}/images --out {seg}")
    sem = f"{root}/semantic"
    ply = f"{full}/point_cloud/iteration_{IT}/point_cloud.ply"
    if os.path.exists(f"{sem}/label.npy") and os.path.exists(ply):
        hdr = open(ply, "rb").read(4000).decode("latin1")
        nv = int(hdr.split("element vertex ")[1].split()[0])
        if np.load(f"{sem}/label.npy").shape[0] != nv:
            print("RELABEL", nv, flush=True)
            subprocess.run(f"rm -f {sem}/*.npy", shell=True)
    if not os.path.exists(f"{sem}/w_things2.npy"):
        sh(f"python label_gaussians.py -m {full} --iteration {IT} --seg_dir {seg} --out_dir {sem}", env)
        lab = np.load(f"{sem}/label.npy")
        np.save(f"{sem}/w_things2.npy", np.where(np.isin(lab, THINGS), 2.0, 1.0).astype(np.float32))
    lab_ = np.load(f"{sem}/label.npy")
    for fn_, wv_ in {"w_things2.npy": 2.0, "w_things05.npy": 0.5, "w_things4.npy": 4.0,
                     "w_things025.npy": 0.25, "w_things075.npy": 0.75}.items():
        if not os.path.exists(f"{sem}/{fn_}"):
            np.save(f"{sem}/{fn_}", np.where(np.isin(lab_, THINGS), wv_, 1.0).astype(np.float32))
            print("WFILE", fn_, flush=True)
    for V, (mode, extra) in VARIANTS.items():
        vd = f"{root}/{V}"
        if not os.path.exists(f"{vd}/buckets/layer_3.ply"):
            cw = f"--class_weights {sem}/{WF.get(V, 'w_things2.npy')}" if mode.startswith("semantic") else ""
            sh(f"python score_sort_partition_mod.py -m {full} --iteration {IT} --out_dir {vd}/buckets "
               f"--score_mode {mode} {cw} {extra}", env)
        prev = None
        for i, (L, r) in enumerate([(l, 1) for l, _ in RES] if V in SAME else RES):
            ld = f"{vd}/{L}_res{r}"
            if not os.path.exists(f"{ld}/point_cloud/iteration_{IT}/point_cloud.ply"):
                cmd = (f"python train.py -s {src(r)} -m {ld} --data_device cuda --lambda_dssim 0.2 {it} "
                       f"--init_gs_path {vd}/buckets/layer_{i}.ply --no_densify --eval")
                if prev:
                    cmd += f" --foundation_gs_path {prev}/point_cloud/iteration_{IT}/point_cloud.ply --dynamic_opacity"
                sh(cmd, env)
            if not os.path.exists(f"{ld}/results.json"):
                sh(f"python render.py -m {ld} --iteration {IT} --skip_train > /dev/null 2>&1", env)
                sh(f"python metrics.py -m {ld} > /dev/null 2>&1", env)
            prev = ld
        if not SMOKE:
            os.makedirs(f"{DRIVE}/models/{ds}/{sc}/s{seed}", exist_ok=True)
            subprocess.run(f"rsync -a --exclude 'train/' {vd} {full} {sem} {DRIVE}/models/{ds}/{sc}/s{seed}/", shell=True)
            print("SYNCED", V, flush=True)
    if not SMOKE:
        dst = f"{DRIVE}/models/{ds}/{sc}"; os.makedirs(dst, exist_ok=True)
        sh(f"rsync -a --exclude 'train/' {root} {dst}/")
        os.makedirs(f"{DRIVE}/semantic", exist_ok=True)
        sh(f"rsync -a {seg} {DRIVE}/semantic/")
        os.makedirs(f"{DRIVE}/done", exist_ok=True)
        open(f"{DRIVE}/done/{tag}", "w").write(time.ctime())
    print("DONE", tag, time.ctime(), flush=True)

combos = [("tandt", "train", 0)] if SMOKE else [(ds, sc, s) for s in SEEDS for ds, sc in SCENES]
if ONLY and not SMOKE:
    combos = [c for c in combos if f"{c[0]}_{c[1]}_s{c[2]}" in ONLY.split(",")]
for c in combos:
    run_combo(*c)
print("ALL_DONE", flush=True)
