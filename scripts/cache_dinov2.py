"""Cache DINOv2 maps in the same format as cache_vjepa.py (control for V-JEPA).

    python scripts/cache_dinov2.py --sequences configs/splits/dev_occlusion.txt --out cache/dinov2
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.data.lasot import read_split  # noqa: E402
from src.data.remote_zip import stream_sequences  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class DINOv2Encoder:
    def __init__(self, model_id="facebook/dinov2-large", grid=16, device=None):
        from transformers import AutoModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=self.dtype).to(self.device).eval()
        self.grid, self.size = grid, grid * self.model.config.patch_size
        self.n_extra = 1 + getattr(self.model.config, "num_register_tokens", 0)

    @torch.no_grad()
    def encode_batch(self, frames):
        # whole frame squashed to size x size, like V-JEPA -> (B, G, G, C)
        x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", antialias=True, align_corners=False)
        x = ((x - MEAN) / STD).to(self.device, self.dtype)
        tokens = self.model(pixel_values=x).last_hidden_state[:, self.n_extra:]
        return tokens.reshape(len(frames), self.grid, self.grid, -1).half().cpu()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sequences", type=Path, default=REPO_ROOT / "configs" / "splits" / "dev_occlusion.txt")
    p.add_argument("--model", default="facebook/dinov2-large")
    p.add_argument("--every", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "cache" / "dinov2")
    p.add_argument("--work", type=Path, default=REPO_ROOT / "tmp_frames")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    a = p.parse_args()

    seqs = sorted(read_split(a.sequences))[a.shard::a.num_shards]
    a.out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in seqs if not (a.out / f"{s}.npz").exists()]
    print(f"shard {a.shard}/{a.num_shards}: {len(seqs)} videos, {len(todo)} to encode", flush=True)
    if not todo:
        return
    enc = DINOv2Encoder(a.model)
    t0, n_maps = time.time(), 0
    for k, (seq, seq_dir, err) in enumerate(stream_sequences(todo, a.work / f"dino_shard{a.shard}"), 1):
        if err is not None:
            print(f"[{k}/{len(todo)}] {seq}: download FAILED ({err})", flush=True)
            continue
        paths = sorted((seq_dir / "img").glob("*.jpg"))
        ts = np.arange(0, len(paths), a.every)
        maps = []
        for b in range(0, len(ts), a.batch):
            frames = [cv2.cvtColor(cv2.imread(str(paths[i])), cv2.COLOR_BGR2RGB) for i in ts[b:b + a.batch]]
            maps.append(enc.encode_batch(frames).numpy())
        np.savez(a.out / f"{seq}.npz", frames=ts, maps=np.concatenate(maps))
        shutil.rmtree(seq_dir, ignore_errors=True)
        n_maps += len(ts)
        el = time.time() - t0
        print(f"[{k}/{len(todo)}] {seq}: {len(ts)} maps, {n_maps / el:.1f} maps/s, "
              f"eta {el / k * (len(todo) - k) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
