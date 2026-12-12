"""Run any adapted tracker (src/tracker/adapters.py) on LaSOT, optionally with V-JEPA relocalization.

    python scripts/run_tracker_lasot.py --tracker odtrack --repo /content/ODTrack --checkpoint ODTrack_L.pth.tar \
        --sequences configs/splits/dev_occlusion.txt --out raw/odtrack_dev/lasot
    ... --vjepa-cache cache/vjepa --reloc-verify 3 --verify-min 0.6 --memory-guard 0.2 --drift-check --motion 0.2

Writes <seq>.txt, _score.txt, _time.txt, _cost.csv (track/hook/verify seconds per frame) and _reloc/_verify/_cands.csv.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.data.lasot import read_split  # noqa: E402
from src.data.remote_zip import stream_sequences  # noqa: E402
from src.tracker.adapters import ADAPTERS, build, run_video  # noqa: E402
from src.tracker.fusion import VJEPACache  # noqa: E402
from src.tracker.relocalize import RelocParams, VJEPARelocalizer  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tracker", required=True, choices=sorted(ADAPTERS))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", help="tracker's own config name, e.g. baseline_large, mcitrack_l384, L-378")
    p.add_argument("--repo", type=Path, help="tracker's code (not needed for ostrack)")
    p.add_argument("--sequences", required=True, help="split file or comma-separated names")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, default=REPO_ROOT / "tmp_frames")
    p.add_argument("--vjepa-cache", type=Path)
    p.add_argument("--reloc-verify", type=int, default=0, metavar="K")
    p.add_argument("--verify-min", type=float, default=0.0)
    p.add_argument("--confident-score", type=float, default=0.6)
    p.add_argument("--calib", type=Path, help="json from calibrate_scores.py: sets --verify-min and --confident-score")
    p.add_argument("--memory-guard", type=float, default=0.0)
    p.add_argument("--drift-check", action="store_true")
    p.add_argument("--motion", type=float, default=0.0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--max-frames", type=int, help="quick tests only")
    a = p.parse_args()

    if a.calib:
        thr = json.loads(a.calib.read_text())[a.tracker]
        a.verify_min = a.confident_score = thr
        print(f"calibrated threshold for {a.tracker}: {thr:.4f}")
    a.out.mkdir(parents=True, exist_ok=True)
    seqs = sorted(read_split(a.sequences)) if Path(a.sequences).is_file() else a.sequences.split(",")
    if a.vjepa_cache:
        missing = [s for s in seqs if not (a.vjepa_cache / f"{s}.npz").exists()]
        if missing:
            sys.exit(f"no V-JEPA cache for {len(missing)} videos, e.g. {missing[:3]}")
    seqs = seqs[a.shard::a.num_shards]
    todo = [s for s in seqs if not (a.out / f"{s}.txt").exists()]
    print(f"shard {a.shard}/{a.num_shards}: {len(seqs)} videos, {len(todo)} to run", flush=True)
    if not todo:
        return

    trk = build(a.tracker, a.checkpoint, a.config, a.repo, a.work / "tracker_output")
    t0, n_frames, failed = time.time(), 0, []
    for k, (seq, seq_dir, err) in enumerate(stream_sequences(todo, a.work / f"shard{a.shard}"), 1):
        if err is not None:
            failed.append(seq)
            print(f"[{k}/{len(todo)}] {seq}: download FAILED ({err})", flush=True)
            continue
        gt = np.loadtxt(seq_dir / "groundtruth.txt", delimiter=",", ndmin=2)
        frames = sorted((seq_dir / "img").glob("*.jpg"))[: a.max_frames]
        hook = None
        if a.vjepa_cache:
            h, w = cv2.imread(str(frames[0])).shape[:2]
            params = RelocParams(candidates=max(a.reloc_verify, 1), confident_score=a.confident_score,
                                 memory_guard=a.memory_guard, drift_check=a.drift_check, motion=a.motion)
            hook = VJEPARelocalizer(VJEPACache(a.vjepa_cache / f"{seq}.npz"), w, h, gt[0], params)
            hook.crop = trk.search_window
        res = run_video(trk, frames, gt[0], hook=hook, verify=a.reloc_verify > 0, verify_min=a.verify_min)
        if hook is not None:
            pd.DataFrame(hook.log).to_csv(a.out / f"{seq}_reloc.csv", index=False)
            if res["checks"]:
                pd.DataFrame(res["checks"]).to_csv(a.out / f"{seq}_verify.csv", index=False)
            if hook.cand_log:
                pd.DataFrame(hook.cand_log).to_csv(a.out / f"{seq}_cands.csv", index=False)
        cost = pd.DataFrame(res["cost"], columns=["track", "hook", "verify", "n_cands"])
        cost["peak_mem_mb"] = res["peak_mem_mb"]
        cost.to_csv(a.out / f"{seq}_cost.csv", index=False, float_format="%.5f")
        np.savetxt(a.out / f"{seq}_score.txt", res["scores"], fmt="%.4f")
        np.savetxt(a.out / f"{seq}_time.txt", res["times"], fmt="%.5f")
        np.savetxt(a.out / f"{seq}.txt", res["boxes"], fmt="%.2f", delimiter="\t")  # last = done marker
        shutil.rmtree(seq_dir, ignore_errors=True)
        n_frames += len(frames)
        el = time.time() - t0
        print(f"[{k}/{len(todo)}] {seq}: {len(frames)} frames, {len(frames) / res['times'].sum():.0f} fps model, "
              f"moved {len(res['moved'])}x, {res['peak_mem_mb']:.0f} MB, eta {el / k * (len(todo) - k) / 60:.0f} min",
              flush=True)
    if failed:
        sys.exit(f"failed: {','.join(failed)} - run again to retry")


if __name__ == "__main__":
    main()
