"""Carry OSTrack's 0.6 score threshold to other trackers by quantile (no GT used).

    python scripts/calibrate_scores.py --ref raw/ostrack_dev/lasot --runs odtrack=raw/odtrack_dev/lasot \
        superdimp=raw/superdimp_dev/lasot --out calib.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def scores(d, seqs=None):
    files = sorted(Path(d).glob("*_score.txt"))
    out = {f.name[: -len("_score.txt")]: np.loadtxt(f) for f in files}
    seqs = seqs or set(out)
    s = np.concatenate([out[k] for k in sorted(seqs) if k in out])
    return s[np.isfinite(s)], set(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True, help="baseline OSTrack run (folder with <seq>_score.txt)")
    p.add_argument("--ref-thr", type=float, default=0.6)
    p.add_argument("--runs", nargs="+", required=True, help="name=folder of each tracker's baseline run")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    ref, ref_seqs = scores(a.ref)
    q = float((ref < a.ref_thr).mean())
    print(f"ostrack: {a.ref_thr} = quantile {q:.3f} of {len(ref)} frames")
    res = {"ostrack": a.ref_thr, "_quantile": q}
    for r in a.runs:
        name, d = r.split("=", 1)
        s, seqs = scores(d, ref_seqs)
        if seqs != ref_seqs:
            print(f"  warning: {name} has {len(seqs & ref_seqs)} of the {len(ref_seqs)} reference videos")
        res[name] = float(np.quantile(s, q))
        print(f"{name}: threshold {res[name]:.4f} (scores {s.min():.3f}..{s.max():.3f}, median {np.median(s):.3f})")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
