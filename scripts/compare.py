"""Paired comparison of experiments against a baseline, with bootstrap confidence intervals.

    python scripts/compare.py --base ostrack_ours_dev ostrack_vjepa_final_dev ostrack_vjepa_final_no_guard_dev
    python scripts/compare.py --base ostrack_ours_dev --all-matching _dev \
        --md results/compare_dev/comparison.md --json results/compare_dev/comparison.json

Reads results/<name>/{per_sequence.csv, episodes.csv} (from scripts/evaluate.py) and compares every variant
with the baseline on the videos both contain.

- AUC / P / NP: mean per-video difference; the 95% CI comes from resampling videos (paired bootstrap).
- ORR_all: recovered share of all absence episodes; episodes are defined by the GT, so they are the same for both runs.
  ORR: recovered share of the episodes where that run was on target before; the denominator differs per run.
  Both are resampled by video (cluster bootstrap), because episodes from one video are not independent.
- sign test: of the videos whose AUC changed by more than --tol, how many improved (two-sided binomial p).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
METRICS = ("AUC", "Precision", "NormPrecision")


def load(name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = RESULTS / name
    if not (d / "per_sequence.csv").exists():
        sys.exit(f"no {d / 'per_sequence.csv'}")
    ps = pd.read_csv(d / "per_sequence.csv").set_index("seq")
    ep = pd.read_csv(d / "episodes.csv") if (d / "episodes.csv").stat().st_size > 1 else pd.DataFrame()
    return ps, ep


def episode_counts(ep: pd.DataFrame, seqs: list[str]) -> np.ndarray:
    """(n_videos, 4): episodes, recovered, locked_before, recovered & locked_before."""
    out = np.zeros((len(seqs), 4))
    if ep.empty:
        return out
    ep = ep.assign(recovered=ep.recovered.astype(bool), locked_before=ep.locked_before.astype(bool))
    g = ep.groupby("seq").agg(n=("recovered", "size"), rec=("recovered", "sum"), lock=("locked_before", "sum"),
                              rec_lock=("recovered", lambda s: (s & ep.loc[s.index, "locked_before"]).sum()))
    g = g.reindex(seqs).fillna(0)
    return g[["n", "rec", "lock", "rec_lock"]].to_numpy(float)


def ci(x: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    return float(np.quantile(x, alpha / 2)), float(np.quantile(x, 1 - alpha / 2))


def compare(base: str, var: str, resamples: int, seed: int, tol: float) -> dict:
    bps, bep = load(base)
    vps, vep = load(var)
    seqs = sorted(set(bps.index) & set(vps.index))
    if not seqs:
        sys.exit(f"{base} and {var} share no videos")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(seqs), size=(resamples, len(seqs)))
    res = dict(variant=var, base=base, n_videos=len(seqs))

    for m in METRICS:
        d = vps.loc[seqs, m].to_numpy() - bps.loc[seqs, m].to_numpy()
        boot = d[idx].mean(1)
        res[m] = dict(base=float(bps.loc[seqs, m].mean()), var=float(vps.loc[seqs, m].mean()),
                      delta=float(d.mean()), ci=ci(boot))
        if m == "AUC":
            better, worse = int((d > tol).sum()), int((d < -tol).sum())
            p = binomtest(better, better + worse).pvalue if better + worse else 1.0
            res["sign"] = dict(better=better, worse=worse, unchanged=len(seqs) - better - worse, p=float(p))

    cb, cv = episode_counts(bep, seqs), episode_counts(vep, seqs)
    if cb[:, 0].sum():
        if not np.array_equal(cb[:, 0], cv[:, 0]):
            print(f"WARNING: {var}: episode counts differ from {base} (different evaluation settings?)")
        for key, num, den in (("ORR_all", 1, 0), ("ORR", 3, 2)):
            def rate(c, ix=None):
                c = c if ix is None else c[ix]
                return 100 * c[..., num].sum(-1) / np.maximum(c[..., den].sum(-1), 1)
            boot = rate(cv, idx) - rate(cb, idx)
            res[key] = dict(base=float(rate(cb)), var=float(rate(cv)), delta=float(rate(cv) - rate(cb)), ci=ci(boot),
                            n_base=int(cb[:, den].sum()), n_var=int(cv[:, den].sum()))
    return res


def fmt(r: dict, key: str) -> str:
    if key not in r:
        return "-"
    v = r[key]
    star = "*" if v["ci"][0] > 0 or v["ci"][1] < 0 else ""
    return f"{v['var']:.2f} ({v['delta']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]){star}"


def table(rows: list[dict]) -> str:
    b = rows[0]
    head = (f"Baseline `{b['base']}` on {b['n_videos']} videos: AUC {b['AUC']['base']:.2f}, "
            f"P {b['Precision']['base']:.2f}, NP {b['NormPrecision']['base']:.2f}"
            + (f", ORR {b['ORR']['base']:.1f}, ORR_all {b['ORR_all']['base']:.1f}" if "ORR" in b else "") + "\n\n")
    lines = ["| variant | AUC (d [95% CI]) | P | NP | ORR | ORR_all | videos +/-/= | sign p |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["sign"]
        lines.append(f"| {r['variant']} | {fmt(r, 'AUC')} | {fmt(r, 'Precision')} | {fmt(r, 'NormPrecision')} | "
                     f"{fmt(r, 'ORR')} | {fmt(r, 'ORR_all')} | {s['better']}/{s['worse']}/{s['unchanged']} | "
                     f"{s['p']:.3f} |")
    note = "\n\n`*` = the 95% CI excludes 0. Videos +/-/=: AUC changed by more than the tolerance up/down, or not.\n"
    return head + "\n".join(lines) + note


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("variants", nargs="*", help="result names under results/")
    p.add_argument("--base", required=True)
    p.add_argument("--all-matching", default=None, metavar="SUFFIX",
                   help="also compare every results/*SUFFIX run that has per_sequence.csv")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tol", type=float, default=0.05, help="AUC change (points) that counts as changed")
    p.add_argument("--md", type=Path, default=None, help="write the markdown table here")
    p.add_argument("--json", type=Path, default=None)
    a = p.parse_args()

    names = list(a.variants)
    if a.all_matching:
        names += sorted(d.name for d in RESULTS.iterdir() if d.name.endswith(a.all_matching)
                        and (d / "per_sequence.csv").exists() and d.name != a.base and d.name not in names)
    if not names:
        sys.exit("no variants given")
    rows = [compare(a.base, n, a.resamples, a.seed, a.tol) for n in names]
    md = table(rows)
    print(md)
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(md)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
