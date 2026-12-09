import os, glob, json, argparse, numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
ap = argparse.ArgumentParser(); ap.add_argument("--images"); ap.add_argument("--out"); a = ap.parse_args()
files = sorted(glob.glob(f"{a.images}/*.jpg") + glob.glob(f"{a.images}/*.png") + glob.glob(f"{a.images}/*.JPG"))
assert files, f"no images found: {a.images}"
name = "facebook/mask2former-swin-large-ade-semantic"
proc = AutoImageProcessor.from_pretrained(name)
model = Mask2FormerForUniversalSegmentation.from_pretrained(name).cuda().eval()
os.makedirs(a.out, exist_ok=True)
for f in files:
    img = Image.open(f).convert("RGB")
    with torch.no_grad():
        out = model(**proc(images=img, return_tensors="pt").to("cuda"))
    seg = proc.post_process_semantic_segmentation(out, target_sizes=[img.size[::-1]])[0]
    Image.fromarray(seg.cpu().numpy().astype(np.uint8)).save(
        f"{a.out}/{os.path.splitext(os.path.basename(f))[0]}.png")
json.dump({int(k): v for k, v in model.config.id2label.items()}, open(f"{a.out}/id2label.json", "w"))
print("seg done:", len(files), "->", a.out)
