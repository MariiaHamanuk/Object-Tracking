"""Label the logged relocation decisions with the GT and test judge rules offline.

    python scripts/analyze_judge.py --results results_raw/judge_log/lasot
    python scripts/analyze_judge.py --results ... --verify-min 0.6 --deltas 0,0.05,0.1,0.15,0.2,0.3

Input: <seq>_cands.csv from scripts/run_ostrack_lasot.py --reloc-verify K (one row per candidate OSTrack re-ran,
with its score and V-JEPA similarity to the first appearance, next to the current box's). For every decision
(frame with candidates) the GT says whether the current box and each candidate were on the target (IoU > 0.5).

A rule is judged by its switches: good = current box off target and the chosen candidate on it; bad = current box
on target and the chosen candidate off it (or the target absent). These are single decisions, not the trajectory
that would follow, so treat the result as a diagnostic for choosing a rule; the real test is a tracking run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src import config as C  # noqa: E402
from src.data.lasot import load_sequence  # noqa: E402
from src.eval.metrics import iou  # noqa: E402


def label(results: Path, thr: float) -> pd.DataFrame:
    rows = []
    for f in sorted(results.glob("*_cands.csv")):
        seq = f.name[: -len("_cands.csv")]
        s = load_sequence(C.DATA_ROOT / seq.rsplit("-", 1)[0] / seq, read_image_size=False)
        d = pd.read_csv(f)
        gt = s.boxes[d.frame.to_numpy()]
        vis = s.present[d.frame.to_numpy()] & s.valid_box[d.frame.to_numpy()]
        d["seq"], d["visible"] = seq, vis
        d["cur_iou"] = np.where(vis, iou(d[["cur_x", "cur_y", "cur_w", "cur_h"]].to_numpy(), gt), 0)
        d["iou"] = np.where(vis, iou(d[["x", "y", "w", "h"]].to_numpy(), gt), 0)
        rows.append(d)
    if not rows:
        sys.exit(f"no *_cands.csv in {results}")
    d = pd.concat(rows, ignore_index=True)
    d["cur_on"], d["on"] = d.cur_iou > thr, d.iou > thr
    return d


def apply_rule(d: pd.DataFrame, verify_min: float, delta: float | None) -> pd.DataFrame:
    """One row per decision: which candidate the rule picks (or none). delta=None: OSTrack only."""
    out = []
    for (seq, frame), g in d.groupby(["seq", "frame"], sort=False):
        score = g.cur_score.iloc[0]
        beat = g[(g.score > max(score, verify_min))]
        pick = beat.loc[beat.score.idxmax()] if len(beat) else None
        if pick is None and delta is not None:
            ok = g[(g.score >= verify_min) & (g.s_first - g.cur_s_first > delta)]
            pick = ok.loc[ok.s_first.idxmax()] if len(ok) else None
        cur_on = bool(g.cur_on.iloc[0])
        out.append(dict(seq=seq, frame=frame, trigger=g.trigger.iloc[0], visible=bool(g.visible.iloc[0]),
                        cur_on=cur_on, any_on=bool(g.on.any()), switched=pick is not None,
                        good=pick is not None and not cur_on and bool(pick.on),
                        bad=pick is not None and cur_on and not bool(pick.on)))
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, required=True, help="folder with <seq>_cands.csv")
    p.add_argument("--verify-min", type=float, default=0.6)
    p.add_argument("--deltas", default="0,0.05,0.1,0.15,0.2,0.25,0.3")
    p.add_argument("--iou-thr", type=float, default=0.5)
    p.add_argument("--out", type=Path, default=None, help="save the labelled candidates (csv)")
    p.add_argument("--json", type=Path, default=None,
                   help="save the rule table and the best delta (most net good switches, ties -> larger delta)")
    a = p.parse_args()

    d = label(a.results, a.iou_thr)
    if a.out:
        d.to_csv(a.out, index=False)
    dec = apply_rule(d, a.verify_min, None)
    print(f"{d.seq.nunique()} videos, {len(dec)} decisions, {len(d)} candidates")
    print("\nWhere the tracker is at decision time (OSTrack-only rule):")
    print(dec.groupby("trigger").agg(decisions=("frame", "size"), target_visible=("visible", "mean"),
                                     current_on_target=("cur_on", "mean"), a_candidate_on_target=("any_on", "mean"),
                                     switched=("switched", "mean")).round(3).to_string())
    missed = dec[~dec.cur_on & dec.any_on & ~dec.switched]
    print(f"\nOSTrack rejected every candidate although one was on target and the current box was not: "
          f"{len(missed)} of {len(dec)} decisions (the room a better judge has)")

    rows = []
    for delta in [None] + [float(x) for x in a.deltas.split(",")]:
        r = apply_rule(d, a.verify_min, delta)
        rows.append(dict(rule="ostrack" if delta is None else f"vjepa d={delta:g}", switches=int(r.switched.sum()),
                         good=int(r.good.sum()), bad=int(r.bad.sum()), net=int(r.good.sum() - r.bad.sum()),
                         drift_good=int(r[r.trigger == "drift"].good.sum()),
                         drift_bad=int(r[r.trigger == "drift"].bad.sum())))
    print("\nRules (good = off target -> on target, bad = on target -> off target):")
    print(pd.DataFrame(rows).to_string(index=False))
    if a.json:
        vj = [(r, float(r["rule"].split("=")[1])) for r in rows if r["rule"] != "ostrack"]
        best = max(vj, key=lambda x: (x[0]["net"], x[1]))
        gain = best[0]["net"] - rows[0]["net"]
        a.json.write_text(json.dumps(dict(rules=rows, best_delta=best[1], net_gain_over_ostrack=gain,
                                          missed=len(missed), decisions=len(dec)), indent=2))
        print(f"best delta {best[1]:g} (net {best[0]['net']} vs OSTrack-only {rows[0]['net']}) -> {a.json}")


if __name__ == "__main__":
    main()
