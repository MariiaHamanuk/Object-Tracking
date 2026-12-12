"""What V-JEPA costs on top of a tracker.

    python scripts/compute_cost.py --bench-encoder --out cost/encoder.json      # GPU: V-JEPA / DINOv2 per map
    python scripts/compute_cost.py --encoder cost/encoder.json --every 8 \
        --pair ostrack=raw/ostrack_dev/lasot,raw/ostrack_vjepa_dev/lasot --pair odtrack=...,... --out cost/summary.txt

Per tracker: base ms/frame, ms/frame added by the relocalizer (hook) and by verifying candidates, the encoder
amortised over --every frames, candidate forwards per 1000 frames, peak GPU memory.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def bench(n=30, clip_len=16):
    import torch

    from scripts.cache_dinov2 import DINOv2Encoder
    from src.vjepa.encoder import VJEPAEncoder

    frames = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(clip_len)]
    res = {}
    for name, enc, call in (("vjepa", lambda: VJEPAEncoder(), lambda e: e.encode_batch([frames])),
                            ("dinov2", lambda: DINOv2Encoder(), lambda e: e.encode_batch(frames[:1]))):
        torch.cuda.reset_peak_memory_stats()
        e = enc()
        for _ in range(3):
            call(e)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            call(e)
        torch.cuda.synchronize()
        res[name] = dict(ms_per_map=1000 * (time.perf_counter() - t) / n,
                         peak_mem_mb=torch.cuda.max_memory_allocated() / 2**20,
                         params_m=sum(p.numel() for p in getattr(e, "model").parameters()) / 1e6)
        print(name, {k: round(v, 1) for k, v in res[name].items()})
        del e
        torch.cuda.empty_cache()
    res["gpu"] = torch.cuda.get_device_name(0)
    return res


def load_cost(d):
    files = sorted(Path(d).glob("*_cost.csv"))
    if not files:
        sys.exit(f"no *_cost.csv in {d}")
    c = pd.concat([pd.read_csv(f).iloc[1:] for f in files], ignore_index=True)  # frame 0 = initialisation
    mem = max(pd.read_csv(f, nrows=1).peak_mem_mb.iloc[0] for f in files)
    return c, mem, len(files)


def summary(pairs, enc, every):
    lines = []
    if enc:
        lines.append(f"GPU {enc['gpu']}; encoders per map: " + ", ".join(
            f"{k} {v['ms_per_map']:.0f} ms, {v['peak_mem_mb']:.0f} MB, {v['params_m']:.0f}M params"
            for k, v in enc.items() if k != "gpu"))
    for p in pairs:
        name, dirs = p.split("=", 1)
        base_d, vj_d = dirs.split(",")
        b, b_mem, nb = load_cost(base_d)
        v, v_mem, nv = load_cost(vj_d)
        base_ms = 1000 * b.track.mean()
        hook_ms, ver_ms = 1000 * v.hook.mean(), 1000 * v.verify.mean()
        enc_ms = enc["vjepa"]["ms_per_map"] / every if enc else float("nan")
        extra = hook_ms + ver_ms + enc_ms
        lines.append(
            f"\n{name} ({nb} / {nv} videos, {len(b)} frames)\n"
            f"  tracker alone     {base_ms:7.1f} ms/frame  ({1000 / base_ms:.0f} fps), {b_mem:.0f} MB\n"
            f"  + relocalizer     {hook_ms:7.1f} ms/frame\n"
            f"  + verification    {ver_ms:7.1f} ms/frame  ({1000 * (v.n_cands > 0).mean():.1f} checks and "
            f"{1000 * v.n_cands.sum() / len(v):.1f} extra forwards per 1000 frames)\n"
            f"  + V-JEPA encoder  {enc_ms:7.1f} ms/frame  (one map every {every} frames)\n"
            f"  total overhead    {extra:7.1f} ms/frame = {100 * extra / base_ms:.0f}% of the tracker, "
            f"{1000 / (base_ms + extra):.0f} fps; tracker run peak {v_mem:.0f} MB"
            + (f" + encoder {enc['vjepa']['peak_mem_mb']:.0f} MB" if enc else ""))
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bench-encoder", action="store_true")
    p.add_argument("--encoder", type=Path, help="json written by --bench-encoder")
    p.add_argument("--every", type=int, default=8)
    p.add_argument("--pair", action="append", default=[], metavar="NAME=BASE_DIR,VJEPA_DIR")
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    if a.bench_encoder:
        res = bench()
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(res, indent=2))
        return
    text = summary(a.pair, json.loads(a.encoder.read_text()) if a.encoder else None, a.every)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text)


if __name__ == "__main__":
    main()
