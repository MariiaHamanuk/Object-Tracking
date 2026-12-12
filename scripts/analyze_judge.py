"""Label logged relocation decisions (<seq>_cands.csv) with the GT and test judge rules offline.

    python scripts/analyze_judge.py --results results_raw/judge_log/lasot --json judge.json
"""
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


def label(results, thr):
    rows = []
    for f in sorted(results.glob("*_cands.csv")):
        seq = f.name[: -len("_cands.csv")]
        s = load_sequence(C.DATA_ROOT / seq.rsplit("-", 1)[0] / seq, read_image_size=False)
        d = pd.read_csv(f)
        fr = d.frame.to_numpy()
        gt, vis = s.boxes[fr], s.present[fr] & s.valid_box[fr]
        d["seq"], d["visible"] = seq, vis
        d["cur_iou"] = np.where(vis, iou(d[["cur_x", "cur_y", "cur_w", "cur_h"]].to_numpy(), gt), 0)
        d["iou"] = np.where(vis, iou(d[["x", "y", "w", "h"]].to_numpy(), gt), 0)
        rows.append(d)
    if not rows:
        sys.exit(f"no *_cands.csv in {results}")
    d = pd.concat(rows, ignore_index=True)
    d["cur_on"], d["on"] = d.cur_iou > thr, d.iou > thr
    return d


def apply_rule(d, verify_min, delta):
    # delta=None: OSTrack only
    out = []
    for (seq, frame), g in d.groupby(["seq", "frame"], sort=False):
        beat = g[g.score > max(g.cur_score.iloc[0], verify_min)]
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
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--verify-min", type=float, default=0.6)
    p.add_argument("--deltas", default="0,0.05,0.1,0.15,0.2,0.25,0.3")
    p.add_argument("--iou-thr", type=float, default=0.5)
    p.add_argument("--out", type=Path)
    p.add_argument("--json", type=Path)
    a = p.parse_args()

    d = label(a.results, a.iou_thr)
    if a.out:
        d.to_csv(a.out, index=False)
    dec = apply_rule(d, a.verify_min, None)
    print(f"{d.seq.nunique()} videos, {len(dec)} decisions, {len(d)} candidates\n")
    print(dec.groupby("trigger").agg(decisions=("frame", "size"), target_visible=("visible", "mean"),
                                     current_on_target=("cur_on", "mean"), a_candidate_on_target=("any_on", "mean"),
                                     switched=("switched", "mean")).round(3).to_string())
    missed = dec[~dec.cur_on & dec.any_on & ~dec.switched]
    print(f"\nmissed (off target, a candidate on target, OSTrack rejected all): {len(missed)} of {len(dec)}\n")

    rows = []
    for delta in [None] + [float(x) for x in a.deltas.split(",")]:
        r = apply_rule(d, a.verify_min, delta)
        dr = r[r.trigger == "drift"]
        rows.append(dict(rule="ostrack" if delta is None else f"vjepa d={delta:g}", delta=delta,
                         switches=int(r.switched.sum()), good=int(r.good.sum()), bad=int(r.bad.sum()),
                         net=int(r.good.sum() - r.bad.sum()),
                         drift_good=int(dr.good.sum()), drift_bad=int(dr.bad.sum())))
    for r in rows:
        print(f"{r['rule']:<14} switches {r['switches']:3}  good {r['good']:3}  bad {r['bad']:3}  net {r['net']:3}"
              f"  (drift {r['drift_good']} good / {r['drift_bad']} bad)")
    if a.json:
        best = max(rows[1:], key=lambda r: (r["net"], r["delta"]))
        rules = [{k: v for k, v in r.items() if k != "delta"} for r in rows]
        a.json.write_text(json.dumps(dict(rules=rules, best_delta=best["delta"],
                                          net_gain_over_ostrack=best["net"] - rows[0]["net"],
                                          missed=len(missed), decisions=len(dec)), indent=2))
        print(f"best delta {best['delta']:g} (net {best['net']} vs {rows[0]['net']}) -> {a.json}")


if __name__ == "__main__":
    main()
