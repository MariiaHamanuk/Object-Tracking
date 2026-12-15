"""Paired bootstrap comparison of runs against a baseline.

    python scripts/compare.py --base ostrack_ours_dev --all-matching _dev --md results/compare_dev/comparison.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = ("AUC", "Precision", "NormPrecision")


def load(name):
    d = RESULTS / name
    if not (d / "per_sequence.csv").exists():
        sys.exit(f"no {d / 'per_sequence.csv'}")
    ps = pd.read_csv(d / "per_sequence.csv").set_index("seq")
    ep = pd.read_csv(d / "episodes.csv") if (d / "episodes.csv").stat().st_size > 1 else pd.DataFrame()
    return ps, ep


def episode_counts(ep, seqs):
    # per video: episodes, recovered, locked_before, recovered & locked_before
    if ep.empty:
        return np.zeros((len(seqs), 4))
    rec, lock = ep.recovered.astype(bool), ep.locked_before.astype(bool)
    g = pd.DataFrame(dict(seq=ep.seq, n=1, rec=rec, lock=lock, rec_lock=rec & lock)).groupby("seq").sum()
    return g.reindex(seqs).fillna(0)[["n", "rec", "lock", "rec_lock"]].to_numpy(float)


def ci(x):
    return float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))


def rate(c, num, den):
    return 100 * c[..., num].sum(-1) / np.maximum(c[..., den].sum(-1), 1)


def compare(base, var, resamples, seed, tol):
    bps, bep = load(base)
    vps, vep = load(var)
    seqs = sorted(set(bps.index) & set(vps.index))
    if not seqs:
        sys.exit(f"{base} and {var} share no videos")
    idx = np.random.default_rng(seed).integers(0, len(seqs), size=(resamples, len(seqs)))
    res = dict(variant=var, base=base, n_videos=len(seqs))

    for m in METRICS:
        b, v = bps.loc[seqs, m].to_numpy(), vps.loc[seqs, m].to_numpy()
        d = v - b
        res[m] = dict(base=float(b.mean()), var=float(v.mean()), delta=float(d.mean()), ci=ci(d[idx].mean(1)))
    d = vps.loc[seqs, "AUC"].to_numpy() - bps.loc[seqs, "AUC"].to_numpy()
    better, worse = int((d > tol).sum()), int((d < -tol).sum())
    p = binomtest(better, better + worse).pvalue if better + worse else 1.0
    res["sign"] = dict(better=better, worse=worse, unchanged=len(seqs) - better - worse, p=float(p))

    cb, cv = episode_counts(bep, seqs), episode_counts(vep, seqs)
    if cb[:, 0].sum():
        if not np.array_equal(cb[:, 0], cv[:, 0]):
            print(f"WARNING: {var}: episode counts differ from {base}")
        for key, num, den in (("ORR_all", 1, 0), ("ORR", 3, 2)):
            rb, rv = rate(cb, num, den), rate(cv, num, den)
            boot = rate(cv[idx], num, den) - rate(cb[idx], num, den)
            res[key] = dict(base=float(rb), var=float(rv), delta=float(rv - rb), ci=ci(boot),
                            n_base=int(cb[:, den].sum()), n_var=int(cv[:, den].sum()))
    return res


def report(rows):
    b = rows[0]
    out = [f"base {b['base']}, {b['n_videos']} videos"]
    for r in rows:
        out.append(f"\n{r['variant']}")
        for key in ("AUC", "Precision", "NormPrecision", "ORR", "ORR_all"):
            if key in r:
                v = r[key]
                star = " *" if v["ci"][0] > 0 or v["ci"][1] < 0 else ""
                out.append(f"  {key:<14}{v['base']:6.2f} -> {v['var']:6.2f}  "
                           f"{v['delta']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]{star}")
        s = r["sign"]
        out.append(f"  videos better/worse/same {s['better']}/{s['worse']}/{s['unchanged']}, sign p={s['p']:.3f}")
    out.append("\n* = 95% CI excludes 0")
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variants", nargs="*")
    p.add_argument("--base", required=True)
    p.add_argument("--all-matching", metavar="SUFFIX")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tol", type=float, default=0.05)
    p.add_argument("--md", type=Path)
    p.add_argument("--json", type=Path)
    a = p.parse_args()

    names = list(a.variants)
    if a.all_matching:
        names += sorted(d.name for d in RESULTS.iterdir() if d.name.endswith(a.all_matching)
                        and (d / "per_sequence.csv").exists() and d.name != a.base and d.name not in names)
    if not names:
        sys.exit("no variants given")
    rows = [compare(a.base, n, a.resamples, a.seed, a.tol) for n in names]
    text = report(rows)
    print(text)
    for path, data in ((a.md, text), (a.json, json.dumps(rows, indent=2))):
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data)


if __name__ == "__main__":
    main()
