"""One interface over several trackers so the V-JEPA relocalizer can sit on any of them.

A tracker needs: initialize(image, box), track(image) -> (box, score), set_box(box), search_window(box),
and snapshot()/restore() of whatever track() changes (memory, hidden state), so candidates can be tried
on the same frame without side effects.
"""
import contextlib
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def square_window(box, factor):
    x, y, w, h = box
    side = math.ceil(math.sqrt(w * h) * factor)
    return round(x + 0.5 * w - side * 0.5), round(y + 0.5 * h - side * 0.5), side


def add_path(repo):
    repo = str(Path(repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    # torch >= 2 dropped torch._six, ODTrack still imports it
    if "torch._six" not in sys.modules:
        import collections.abc, types
        six = types.ModuleType("torch._six")
        six.string_classes, six.int_classes, six.container_abcs = (str, bytes), int, collections.abc
        sys.modules["torch._six"] = six


def write_local_env(repo, save_dir):
    # OSTrack / ODTrack / MCITrack read their paths from lib/test/evaluation/local.py
    local = Path(repo) / "lib" / "test" / "evaluation" / "local.py"
    if not local.exists():
        local.write_text(
            "from lib.test.evaluation.environment import EnvSettings\n\n"
            "def local_env_settings():\n"
            "    settings = EnvSettings()\n"
            f"    settings.prj_dir = r'{Path(repo).resolve()}'\n"
            f"    settings.save_dir = r'{Path(save_dir).resolve()}'\n"
            "    return settings\n")


class Tracker:
    name = "base"

    def initialize(self, image, box):
        raise NotImplementedError

    def track(self, image):
        raise NotImplementedError

    def set_box(self, box):
        raise NotImplementedError

    def search_window(self, box):
        raise NotImplementedError

    def snapshot(self):
        # shallow: lists/dicts copied, tensors shared (track() replaces them, never edits in place)
        return {k: v.copy() if isinstance(v, (list, dict)) else v for k, v in vars(self.t).items()}

    def restore(self, snap):
        vars(self.t).clear()
        vars(self.t).update({k: v.copy() if isinstance(v, (list, dict)) else v for k, v in snap.items()})

    def frozen(self):
        # no model updates while candidates are tried
        return contextlib.nullcontext()


class _ScoreMapTracker(Tracker):
    # OSTrack-style code bases: tracker.state is x,y,w,h, the score is the peak of the score map

    def _record_scores(self):
        net, forward = self.t.network, self.t.network.forward
        self.last_score = np.nan

        def forward_with_score(*args, **kwargs):
            out = forward(*args, **kwargs)
            o = out[-1] if isinstance(out, list) else out
            self.last_score = float(o["score_map"].max())
            return out

        net.forward = forward_with_score

    def initialize(self, image, box):
        self.t.initialize(image, {"init_bbox": [float(v) for v in box]})

    def track(self, image):
        out = self.t.track(image)
        return np.asarray(out["target_bbox"], dtype=float), self._score(out)

    def _score(self, out):
        return self.last_score

    def set_box(self, box):
        self.t.state = [float(v) for v in box]

    def search_window(self, box):
        return square_window(box, self.t.params.search_factor)

    def snapshot(self):
        snap = super().snapshot()
        snap["_last_score"] = self.last_score
        return snap

    def restore(self, snap):
        snap = dict(snap)
        self.last_score = snap.pop("_last_score")
        super().restore(snap)


class OSTrackAdapter(_ScoreMapTracker):
    name = "ostrack"

    def __init__(self, checkpoint, config="vitb_256_mae_ce_32x4_ep300", repo=None, save_dir=None, **_):
        repo = Path(repo or REPO_ROOT / "baselines" / "OSTrack")
        add_path(repo)
        write_local_env(repo, save_dir or REPO_ROOT / "output")
        from lib.test.parameter.ostrack import parameters
        from lib.test.tracker.ostrack import OSTrack

        params = parameters(config)
        params.checkpoint, params.debug = str(checkpoint), 0
        self.t = OSTrack(params, "lasot")
        self._record_scores()


class OSTrack384Adapter(OSTrackAdapter):
    """Same code, 384 px search region (search factor 5)."""
    name = "ostrack384"

    def __init__(self, checkpoint, config="vitb_384_mae_ce_32x4_ep300", repo=None, save_dir=None, **_):
        super().__init__(checkpoint, config=config, repo=repo, save_dir=save_dir)


class ODTrackAdapter(_ScoreMapTracker):
    name = "odtrack"

    def __init__(self, checkpoint, config="baseline_large", repo=None, save_dir=None, **_):
        add_path(repo)
        write_local_env(repo, save_dir or REPO_ROOT / "output")
        from lib.test.parameter.odtrack import parameters
        from lib.test.tracker.odtrack import ODTrack

        params = parameters(config)
        params.checkpoint, params.debug = str(checkpoint), 0
        self.t = ODTrack(params)
        self._record_scores()

    # the temporal token lives on the network, not on the tracker
    def initialize(self, image, box):
        self.t.network.track_query = None
        super().initialize(image, box)

    def snapshot(self):
        snap = super().snapshot()
        snap["_track_query"] = self.t.network.track_query
        return snap

    def restore(self, snap):
        snap = dict(snap)
        self.t.network.track_query = snap.pop("_track_query")
        super().restore(snap)


class MCITrackAdapter(_ScoreMapTracker):
    name = "mcitrack"

    def __init__(self, checkpoint, config="mcitrack_l384", repo=None, save_dir=None, **_):
        add_path(repo)
        write_local_env(repo, save_dir or REPO_ROOT / "output")
        import lib.models.mcitrack.encoder as enc
        from lib.test.parameter.mcitrack import parameters
        from lib.test.tracker.mcitrack import MCITRACK

        enc.is_main_process = lambda: False  # otherwise it loads the ImageNet backbone before our checkpoint
        params = parameters(config)
        params.checkpoint, params.debug = str(checkpoint), 0
        self.t = MCITRACK(params, "lasot")
        self.last_score = np.nan

    def _score(self, out):
        return float(out["best_score"])


class SuperDiMPAdapter(Tracker):
    name = "superdimp"

    def __init__(self, checkpoint, config="super_dimp", repo=None, save_dir=None, **_):
        add_path(repo)
        net_dir = Path(checkpoint).resolve().parent
        local = Path(repo) / "pytracking" / "evaluation" / "local.py"
        if not local.exists():
            local.write_text(
                "from pytracking.evaluation.environment import EnvSettings\n\n"
                "def local_env_settings():\n"
                "    settings = EnvSettings()\n"
                f"    settings.network_path = r'{net_dir}/'\n"
                "    return settings\n")
        ltr_local = Path(repo) / "ltr" / "admin" / "local.py"
        if not ltr_local.exists():
            ltr_local.write_text("class EnvironmentSettings:\n    def __init__(self):\n"
                                 "        self.workspace_dir = ''\n        self.tensorboard_dir = ''\n"
                                 f"        self.pretrained_networks = r'{net_dir}/'\n")
        import importlib
        from pytracking.tracker.dimp import DiMP

        params = importlib.import_module(f"pytracking.parameter.dimp.{config}").parameters()
        params.debug, params.visualization = 0, False
        self.t = DiMP(params)

    def initialize(self, image, box):
        self.t.initialize(image, {"init_bbox": [float(v) for v in box]})

    def track(self, image):
        out = self.t.track(image)
        score = next(v for k, v in self.t.debug_info.items() if k.startswith("max_score"))
        return np.asarray(out["target_bbox"], dtype=float), float(score)

    def set_box(self, box):
        import torch

        x, y, w, h = [float(v) for v in box]
        t = self.t
        t.pos = torch.Tensor([y + (h - 1) / 2, x + (w - 1) / 2])
        scale = math.sqrt(w * h / float(t.base_target_sz.prod()))
        if getattr(t, "min_scale_factor", None) is not None:
            scale = float(np.clip(scale, float(t.min_scale_factor), float(t.max_scale_factor)))
        t.target_scale = scale
        t.target_sz = t.base_target_sz * scale
        t.pos_iounet = t.pos.clone()

    def search_window(self, box):
        return square_window(box, self.t.params.search_area_scale)

    @contextlib.contextmanager
    def frozen(self):
        p = self.t.params
        old = p.get("update_classifier", False)
        p.update_classifier = False
        try:
            yield
        finally:
            p.update_classifier = old


LORAT = {  # name, template size, search size, template / search feature size, search area factor
    "B-224": ("ViT-B/14", 112, 224, 8, 16, 4.0),
    "B-378": ("ViT-B/14", 196, 378, 14, 27, 5.0),
    "L-224": ("ViT-L/14", 112, 224, 8, 16, 4.0),
    "L-378": ("ViT-L/14", 196, 378, 14, 27, 5.0),
    "g-378": ("ViT-g/14", 196, 378, 14, 27, 5.0),
}


class LoRATAdapter(Tracker):
    # rebuilt from trackit's one_stream pipeline for a single video (LoRAT v1)
    name = "lorat"
    window_penalty, template_factor, min_size = 0.45, 2.0, 10.0

    def __init__(self, checkpoint, config="L-378", repo=None, fp16=True, **_):
        import safetensors.torch
        import torch

        add_path(repo)
        from trackit.core.transforms.dataset_norm_stats import get_dataset_norm_stats_transform
        from trackit.models.backbone.dinov2.builder import build_dino_v2_backbone
        from trackit.models.methods.LoRAT.funcs.vit_lora_utils import attach_lora_state_dict_hooks_
        from trackit.models.methods.LoRAT.lorat import LoRAT_DINOv2

        vit, self.z_sz, self.x_sz, zf, xf, self.area = LORAT[config]
        model = LoRAT_DINOv2(build_dino_v2_backbone(name=vit, load_pretrained=False), (zf, zf), (xf, xf))
        attach_lora_state_dict_hooks_(model)
        safetensors.torch.load_model(model, str(checkpoint), strict=True)
        self.model = model.cuda().eval()
        self.stride = self.z_sz / zf
        self.norm = get_dataset_norm_stats_transform("imagenet", inplace=True)
        self.fp16 = fp16
        self.window = torch.outer(torch.hann_window(xf, periodic=False),
                                  torch.hann_window(xf, periodic=False)).flatten().cuda()
        self.t = self  # snapshot / restore work on this object's state
        self.box = None

    def snapshot(self):
        return dict(box=self.box.copy())

    def restore(self, snap):
        self.box = snap["box"].copy()

    @staticmethod
    def _xyxy(box):
        x, y, w, h = [float(v) for v in box]
        return np.array([x, y, x + w, y + h])

    def _crop(self, image, box, factor, size, mean=None):
        from trackit.core.utils.siamfc_cropping import apply_siamfc_cropping, get_siamfc_cropping_params

        params = get_siamfc_cropping_params(box, factor, np.array([size, size]))
        crop, mean, params = apply_siamfc_cropping(image, np.array([size, size]), params, "bilinear", False, mean)
        crop = crop / 255.0
        self.norm(crop)
        return crop, mean, params

    def _image(self, image):
        import torch

        return torch.from_numpy(image).permute(2, 0, 1).float().cuda()

    def initialize(self, image, box):
        import torch
        from trackit.runners.evaluation.distributed.tracker_evaluator.default.pipelines.utils.bbox_mask_gen import \
            get_foreground_bounding_box

        z_box = self._xyxy(box)
        self.z, self.mean, params = self._crop(self._image(image), z_box, self.template_factor, self.z_sz)
        fg = get_foreground_bounding_box(z_box, params, (self.stride, self.stride))
        n = self.z_sz // int(self.stride)
        fg = np.clip(fg, 0, n)
        mask = torch.zeros((n, n), dtype=torch.long)
        mask[fg[1]:fg[3], fg[0]:fg[2]] = 1
        self.mask = mask.cuda()
        self.box = z_box

    def _search_box(self):
        b = self.box.copy()
        c, wh = (b[:2] + b[2:]) / 2, np.maximum(b[2:] - b[:2], self.min_size)
        return np.concatenate([c - wh / 2, c + wh / 2])

    def track(self, image):
        import torch
        from trackit.core.utils.siamfc_cropping import apply_siamfc_cropping_to_boxes, reverse_siamfc_cropping_params

        img = self._image(image)
        x, _, params = self._crop(img, self._search_box(), self.area, self.x_sz, self.mean)
        with torch.no_grad(), torch.autocast("cuda", torch.float16, enabled=self.fp16):
            out = self.model(self.z[None], x[None], self.mask[None])
        score_map = out["score_map"].float().sigmoid().flatten()
        penalised = score_map * (1 - self.window_penalty) + self.window * self.window_penalty
        k = int(penalised.argmax())
        score = float(score_map[k])
        box = out["boxes"].float().view(-1, 4)[k].cpu().numpy().astype(np.float64) * self.x_sz
        box = apply_siamfc_cropping_to_boxes(box, reverse_siamfc_cropping_params(params))
        h, w = image.shape[:2]
        box = np.clip(box, 0, [w, h, w, h])
        if box[2] > box[0] and box[3] > box[1]:
            self.box = box
        return np.array([box[0], box[1], box[2] - box[0], box[3] - box[1]]), score

    def set_box(self, box):
        self.box = self._xyxy(box)

    def search_window(self, box):
        x, y, w, h = [max(float(v), self.min_size) if i > 1 else float(v) for i, v in enumerate(box)]
        side = math.sqrt((w + (self.area - 1) * (w + h) / 2) * (h + (self.area - 1) * (w + h) / 2))
        return round(x + w / 2 - side / 2), round(y + h / 2 - side / 2), math.ceil(side)


ADAPTERS = {a.name: a for a in (OSTrackAdapter, OSTrack384Adapter, ODTrackAdapter, MCITrackAdapter, SuperDiMPAdapter, LoRATAdapter)}


def build(name, checkpoint, config=None, repo=None, save_dir=None):
    cls = ADAPTERS[name]
    kw = dict(repo=repo, save_dir=save_dir)
    if config:
        kw["config"] = config
    return cls(checkpoint, **kw)


def default_choice(score, out_scores, min_score=0.0):
    if not out_scores:
        return None
    k = int(np.argmax(out_scores))
    return k if out_scores[k] > max(score, min_score) else None


def run_video(trk, frames, init_box, hook=None, verify=False, verify_min=0.0):
    """Track frames; hook(i, box, score[, image]) may return candidates (see OSTrackRunner.track)."""
    import time

    import cv2
    import torch

    n = len(frames)
    boxes, scores = np.zeros((n, 4)), np.full(n, np.nan)
    cost = np.zeros((n, 4))  # seconds: track, hook, verify; number of candidate forwards
    moved, checks = [], []
    cached = getattr(hook, "cached", None)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for i, f in enumerate(frames):
        image = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        pre = trk.snapshot() if verify and i > 0 and (cached is None or i in cached) else None
        if i == 0:
            trk.initialize(image, init_box)
            boxes[0] = init_box
        else:
            boxes[i], scores[i] = trk.track(image)
        t1 = time.perf_counter()
        if hook is None:
            cands = None
        elif getattr(hook, "needs_image", False):
            cands = hook(i, boxes[i], scores[i], image)
        else:
            cands = hook(i, boxes[i], scores[i])
        t2 = time.perf_counter()
        if cands is not None:
            cands = [cands] if np.ndim(cands) == 1 else list(cands)
            if not verify:
                trk.set_box(cands[0])
                moved.append(i)
            else:
                post = trk.snapshot()
                pre = pre or post
                outs, out_scores, states = [], [], []
                with trk.frozen():
                    for c in cands:
                        trk.restore(pre)
                        trk.set_box(c)
                        b, s = trk.track(image)
                        outs.append(np.asarray(b, dtype=float))
                        out_scores.append(float(s))
                        states.append(trk.snapshot())
                if hasattr(hook, "judge"):
                    k = hook.judge(i, np.asarray(boxes[i], dtype=float), float(scores[i]), outs, out_scores, verify_min)
                else:
                    k = default_choice(float(scores[i]), out_scores, verify_min)
                checks.append(dict(frame=i, score=float(scores[i]), n_candidates=len(cands),
                                   best_score=out_scores[k] if k is not None else float(scores[i]),
                                   accepted=k is not None, best_index=-1 if k is None else k))
                if k is None:
                    trk.restore(post)
                else:
                    trk.restore(states[k])
                    boxes[i], scores[i] = outs[k], out_scores[k]
                    moved.append(i)
                cost[i, 3] = len(cands)
        t3 = time.perf_counter()
        cost[i, :3] = t1 - t0, t2 - t1, t3 - t2
    mem = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    return dict(boxes=boxes, scores=scores, times=cost[:, :3].sum(1), cost=cost, peak_mem_mb=mem,
                moved=np.array(moved, dtype=int), checks=checks)
