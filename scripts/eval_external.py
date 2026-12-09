"""Evaluate other trackers' published raw LaSOT results with our metrics (AUC/P/NP and ORR) on our splits.

    python scripts/eval_external.py --name samurai_l --src data/sota_raw/samurai --pattern samurai_large
    python scripts/eval_external.py --table results/sota_comparison/table.md

For --name: finds, under --src (zips are extracted first), the folder that holds the most LaSOT test videos as
<seq>.txt (optionally only paths containing --pattern), converts the boxes to tab-separated x,y,w,h in
data/sota_norm/<name>/, and runs scripts/evaluate.py on the 280 test videos, dev and holdout ->
results/sota_<name>_{test,dev,holdout}/. --table summarises every results/sota_*_test run.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src import config as C  # noqa: E402
from src.data.lasot import read_split  # noqa: E402

# published LaSOT AUC (source: each repo's README / model zoo), to check our re-evaluation; type = how it handles loss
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


def extract(src: Path):
    for z in src.rglob("*.zip"):
        out = z.with_suffix("")
        if not out.exists():
            with zipfile.ZipFile(z) as f:
                f.extractall(out)
            extract(out)  # zips inside zips


def find_dir(src: Path, test: set[str], pattern: str | None) -> Path:
    best, n_best = None, 0
    dirs = {p.parent for p in src.rglob("*.txt")}
    for d in dirs:
        if pattern and pattern not in str(d):
            continue
        n = sum((d / f"{s}.txt").exists() for s in test)
        if n > n_best:
            best, n_best = d, n
    if best is None:
        sys.exit(f"no LaSOT result files under {src}" + (f" matching {pattern!r}" if pattern else ""))
    print(f"{best}: {n_best}/{len(test)} test videos")
    return best


def load_any(path: Path) -> np.ndarray:
    rows = [list(map(float, re.split(r"[,\s]+", line.strip()))) for line in path.read_text().splitlines()
            if line.strip()]
    a = np.array(rows, dtype=float)
    if a.ndim != 2 or a.shape[1] < 4:
        raise ValueError(f"{path}: unexpected shape {a.shape}")
    return a[:, :4]


def normalize(d: Path, out: Path, test: set[str], xyxy: bool = False):
    out.mkdir(parents=True, exist_ok=True)
    for s in sorted(test):
        if (d / f"{s}.txt").exists():
            b = load_any(d / f"{s}.txt")
            if xyxy:  # x1, y1, x2, y2 with inclusive corners (GlobalTrack) -> x, y, w, h
                b[:, 2:] = b[:, 2:] - b[:, :2] + 1
            np.savetxt(out / f"{s}.txt", b, fmt="%.2f", delimiter="\t")


def run(name: str, src: Path, pattern: str | None, xyxy: bool = False):
    test = read_split(C.SPLIT_FILE)
    extract(src)
    norm = REPO_ROOT / "data" / "sota_norm" / name
    normalize(find_dir(src, test, pattern), norm, test, xyxy)
    for split, f in SPLITS.items():
        cmd = [sys.executable, str(REPO_ROOT / "scripts/evaluate.py"), "--results", str(norm),
               "--name", f"sota_{name}_{split}"] + (["--sequences", str(f)] if f else [])
        out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        print(f"  {split}: {out.splitlines()[0] if out else ''}")


def table(path: Path):
    rows = []
    for d in sorted((REPO_ROOT / "results").glob("sota_*_test")):
        name = d.name[len("sota_"):-len("_test")]
        r = {}
        for split in SPLITS:
            f = REPO_ROOT / "results" / f"sota_{name}_{split}" / "metrics.json"
            if f.exists():
                r[split] = json.loads(f.read_text())
        rows.append((name, r))
    rows.sort(key=lambda x: -x[1]["test"]["overall"]["AUC"])

    def cell(r, split, key):
        if split not in r:
            return "-"
        m = r[split]
        if key in ("AUC", "Precision"):
            return f"{m['overall'][key]:.1f}"
        return f"{m['occlusion'][key]:.1f}"

    def by_len(r, split):
        b = r[split]["occlusion"]["ORR_by_length"] if split in r else {}
        return " / ".join(f"{b[k]['ORR']:.0f}" if b.get(k, {}).get("ORR") is not None else "-"
                          for k in ("1-5", "6-30", "31-150", ">150"))

    lines = ["| tracker | type | published AUC | test AUC (n=280) | dev AUC | dev ORR | dev ORR_all | holdout AUC | "
             "holdout ORR | holdout ORR_all | holdout ORR by length 1-5 / 6-30 / 31-150 / >150 |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows:
        pub, kind = PUBLISHED.get(name, (None, ""))
        cells = [name, kind, "-" if pub is None else pub, cell(r, "test", "AUC"), cell(r, "dev", "AUC"),
                 cell(r, "dev", "ORR"), cell(r, "dev", "ORR_all"), cell(r, "holdout", "AUC"), cell(r, "holdout", "ORR"),
                 cell(r, "holdout", "ORR_all"), by_len(r, "holdout")]
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    md = "\n".join(lines) + "\n"
    print(md)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(md)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name")
    p.add_argument("--src", type=Path)
    p.add_argument("--pattern", default=None, help="only folders whose path contains this")
    p.add_argument("--xyxy", action="store_true", help="the files hold x1,y1,x2,y2 (inclusive) instead of x,y,w,h")
    p.add_argument("--table", type=Path, default=None)
    a = p.parse_args()
    if a.name:
        run(a.name, a.src, a.pattern, a.xyxy)
    if a.table:
        table(a.table)


if __name__ == "__main__":
    main()
