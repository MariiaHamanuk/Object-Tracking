"""Evaluate other trackers' raw LaSOT results with our metrics.

    python scripts/eval_external.py --name samurai_l --src data/sota_raw/samurai --pattern samurai_large
    python scripts/eval_external.py --table results/sota_comparison/table.md
"""
import argparse
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src import config as C  # noqa: E402
from src.data.lasot import read_split  # noqa: E402

# published LaSOT AUC, type
PUBLISHED = {
    "ostrack256": (69.1, "one-stream ViT, local search (our base)"),
    "ostrack384": (71.1, "same, 384 px input"),
    "odtrack_b": (73.2, "video-level, temporal token propagation"),
    "odtrack_l": (74.0, "video-level, temporal token propagation"),
    "lorat_b": (71.7, "ViT + LoRA, DINOv2 backbone"),
    "lorat_l378": (75.1, "ViT + LoRA, DINOv2 backbone"),
    "lorat_g378": (76.2, "ViT + LoRA, DINOv2 backbone"),
    "mcitrack_b224": (75.3, "video-level, Mamba hidden-state context"),
    "mcitrack_l384": (76.6, "video-level, Mamba hidden-state context"),
    "artrackv2_b256": (71.6, "autoregressive trajectory"),
    "samurai_l": (74.2, "SAM 2 + motion-aware memory (zero-shot)"),
    "samurai_bp": (None, "SAM 2 + motion-aware memory (zero-shot)"),
    "tomp101": (68.5, "transformer model predictor"),
    "keeptrack": (67.1, "distractor association (target candidate matching)"),
    "superdimp": (63.1, "online discriminative model"),
    "superdimp_mu": (65.8, "+ LTMU meta-updater (long-term)"),
    "dimp_ltmu": (60.5, "DiMP + LTMU: meta-updater + global re-detection"),
    "globaltrack": (52.1, "pure global search, no motion prior (long-term)"),
}

SPLITS = {"test": None, "dev": REPO_ROOT / "configs/splits/dev_occlusion.txt",
          "holdout": REPO_ROOT / "configs/splits/test_holdout.txt"}
LENGTHS = ("1-5", "6-30", "31-150", ">150")


def extract(src):
    for z in src.rglob("*.zip"):
        out = z.with_suffix("")
        if not out.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(out)
            extract(out)


def find_dir(src, test, pattern):
    dirs = [d for d in {p.parent for p in src.rglob("*.txt")} if not pattern or pattern in str(d)]
    counts = {d: sum((d / f"{s}.txt").exists() for s in test) for d in dirs}
    best = max(counts, key=counts.get, default=None)
    if best is None or counts[best] == 0:
        sys.exit(f"no LaSOT result files under {src}" + (f" matching {pattern!r}" if pattern else ""))
    print(f"{best}: {counts[best]}/{len(test)} test videos")
    return best


def load_any(path):
    a = np.array([[float(x) for x in re.split(r"[,\s]+", l.strip())] for l in path.read_text().splitlines()
                  if l.strip()])
    if a.ndim != 2 or a.shape[1] < 4:
        raise ValueError(f"{path}: unexpected shape {a.shape}")
    return a[:, :4]


def normalize(d, out, test, xyxy=False):
    out.mkdir(parents=True, exist_ok=True)
    for s in sorted(test):
        if (d / f"{s}.txt").exists():
            b = load_any(d / f"{s}.txt")
            if xyxy:  # inclusive corners (GlobalTrack)
                b[:, 2:] = b[:, 2:] - b[:, :2] + 1
            np.savetxt(out / f"{s}.txt", b, fmt="%.2f", delimiter="\t")


def run(name, src, pattern, xyxy=False):
    test = read_split(C.SPLIT_FILE)
    extract(src)
    norm = REPO_ROOT / "data" / "sota_norm" / name
    normalize(find_dir(src, test, pattern), norm, test, xyxy)
    for split, f in SPLITS.items():
        cmd = [sys.executable, str(REPO_ROOT / "scripts/evaluate.py"), "--results", str(norm),
               "--name", f"sota_{name}_{split}"] + (["--sequences", str(f)] if f else [])
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        print(f"  {split}: {out.splitlines()[0] if out else ''}")


def summary_row(name):
    pub, kind = PUBLISHED.get(name, (None, ""))
    row = dict(tracker=name, type=kind, published=pub)
    for split in SPLITS:
        f = REPO_ROOT / "results" / f"sota_{name}_{split}" / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        row[f"{split}_AUC"] = m["overall"]["AUC"]
        if split != "test":
            row[f"{split}_ORR"] = m["occlusion"]["ORR"]
            row[f"{split}_ORR_all"] = m["occlusion"]["ORR_all"]
        if split == "holdout":
            b = m["occlusion"]["ORR_by_length"]
            row["holdout_ORR_by_len"] = " / ".join(
                f"{b[k]['ORR']:.0f}" if b.get(k, {}).get("ORR") is not None else "-" for k in LENGTHS)
    return row


def table(path):
    names = [d.name[len("sota_"):-len("_test")] for d in sorted((REPO_ROOT / "results").glob("sota_*_test"))]
    df = pd.DataFrame([summary_row(n) for n in names]).sort_values("test_AUC", ascending=False)
    text = df.to_string(index=False, float_format="%.1f", na_rep="-") + "\n"
    print(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name")
    p.add_argument("--src", type=Path)
    p.add_argument("--pattern")
    p.add_argument("--xyxy", action="store_true", help="files hold x1,y1,x2,y2")
    p.add_argument("--table", type=Path)
    a = p.parse_args()
    if a.name:
        run(a.name, a.src, a.pattern, a.xyxy)
    if a.table:
        table(a.table)


if __name__ == "__main__":
    main()
