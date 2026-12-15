"""Demo GIF: LaSOT truck-16, frames 6080-6320. The truck hides behind a news banner; OSTrack stays on the
banner for ~100 frames, OSTrack + V-JEPA relocation finds the truck again.

    python demo/make_demo.py            # writes demo/truck16_demo.gif (frames streamed from HuggingFace)

Boxes: green = ground truth, red = OSTrack, blue = OSTrack + V-JEPA. Predictions are from the dev run on
Kaggle (results_raw/mt_ostrack_dev, mt_ostrack_vjepa_dev), copied here.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.remote_zip import extract_frames, open_class_zip  # noqa: E402

SEQ, FIRST, LAST, STEP = "truck-16", 6080, 6320, 2
WIDTH = 640
DEMO = Path(__file__).resolve().parent
WORK = ROOT / "tmp_frames"
COLORS = {"ground truth": (40, 200, 80), "OSTrack": (230, 40, 40), "OSTrack + V-JEPA": (40, 120, 255)}


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(x2 - x1, 0) * max(y2 - y1, 0)
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def main():
    seq_dir = extract_frames(open_class_zip("truck"), SEQ, range(FIRST, LAST + 1), WORK)
    gt = np.loadtxt(seq_dir / "groundtruth.txt", delimiter=",")
    occ = np.loadtxt(seq_dir / "full_occlusion.txt", delimiter=",")
    base = np.loadtxt(DEMO / "truck-16_ostrack.txt", delimiter="\t")
    ours = np.loadtxt(DEMO / "truck-16_ostrack_vjepa.txt", delimiter="\t")
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    frames = []
    for f in range(FIRST, LAST + 1, STEP):
        img = Image.open(seq_dir / "img" / f"{f + 1:08d}.jpg").convert("RGB")
        s = WIDTH / img.width
        img = img.resize((WIDTH, round(img.height * s)))
        d = ImageDraw.Draw(img)
        boxes = {"ground truth": gt[f], "OSTrack": base[f], "OSTrack + V-JEPA": ours[f]}
        for name, b in boxes.items():
            if name == "ground truth" and occ[f]:
                continue
            x, y, w, h = (v * s for v in b)
            d.rectangle([x, y, x + w, y + h], outline=COLORS[name], width=3)
        # legend with IoU against ground truth
        d.rectangle([0, 0, WIDTH, 26 + 20 * 2], fill=(0, 0, 0))
        d.text((8, 4), f"truck-16  frame {f}" + ("   TARGET OCCLUDED" if occ[f] else ""), fill="white", font=font)
        for i, name in enumerate(("OSTrack", "OSTrack + V-JEPA")):
            v = "-" if occ[f] else f"{iou(boxes[name], gt[f]):.2f}"
            d.text((8, 24 + 20 * i), f"{name}: IoU {v}", fill=COLORS[name], font=font)
        d.text((WIDTH - 175, 24), "green = ground truth", fill=COLORS["ground truth"], font=font)
        frames.append(img.quantize(colors=128, method=Image.Quantize.MEDIANCUT))

    out = DEMO / "truck16_demo.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=66, loop=0, optimize=True)
    print(out, f"{out.stat().st_size / 1e6:.1f} MB, {len(frames)} frames")


if __name__ == "__main__":
    main()
