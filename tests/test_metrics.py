"""Checks of the evaluation code on hand-made boxes and occlusions.

    python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.metrics import iou, sequence_curves, sequence_errors, summarize  # noqa: E402
from src.eval.occlusion import episodes, summarize_episodes  # noqa: E402


def boxes(*b):
    return np.array(b, dtype=float)


# ---------- IoU ----------

def test_iou_identical_is_one():
    b = boxes([10, 10, 20, 20])
    assert iou(b, b)[0] == pytest.approx(1.0)


def test_iou_disjoint_is_zero():
    assert iou(boxes([0, 0, 10, 10]), boxes([50, 50, 10, 10]))[0] == 0.0


def test_iou_half_overlap():
    # 10x10 boxes shifted by 5 px: intersection 50, union 150
    assert iou(boxes([0, 0, 10, 10]), boxes([5, 0, 10, 10]))[0] == pytest.approx(1 / 3)


def test_iou_empty_box_is_zero():
    assert iou(boxes([0, 0, 0, 0]), boxes([0, 0, 0, 0]))[0] == 0.0


# ---------- AUC / Precision ----------

def make_gt(n=50):
    return np.tile([100.0, 100.0, 40.0, 30.0], (n, 1)) + np.arange(n)[:, None] * [2, 1, 0, 0]


def test_perfect_tracker_scores_100():
    gt = make_gt()
    curves = sequence_curves(sequence_errors(gt.copy(), gt, np.ones(len(gt), bool)))
    s = summarize([curves])
    # the success curve counts IoU > threshold, so the last threshold (1.0) is never passed: AUC = 20/21
    assert s["AUC"] == pytest.approx(100 * 20 / 21)
    assert s["Precision"] == pytest.approx(100)
    assert s["NormPrecision"] == pytest.approx(100)


def test_lost_tracker_scores_only_first_frame():
    gt = make_gt()
    pred = np.tile([900.0, 900.0, 10.0, 10.0], (len(gt), 1))   # frame 0 is replaced by GT (pytracking rule)
    s = summarize([sequence_curves(sequence_errors(pred, gt, np.ones(len(gt), bool)))])
    assert s["Precision"] == pytest.approx(100 / len(gt))


def test_absent_frames_count_as_failures():
    gt = make_gt()
    visible = np.ones(len(gt), bool)
    visible[10:20] = False
    s = summarize([sequence_curves(sequence_errors(gt.copy(), gt, visible))])
    assert s["Precision"] == pytest.approx(100 * 40 / 50)


def test_short_prediction_is_rejected():
    gt = make_gt()
    with pytest.raises(ValueError):
        sequence_errors(gt[:10], gt, np.ones(len(gt), bool))


# ---------- occlusion episodes, ORR ----------

def occlusion_case(iou_after, n=100, occ=(40, 50)):
    """One full occlusion at frames [occ[0], occ[1]); tracker on target before, `iou_after` after."""
    full = np.zeros(n, bool)
    full[occ[0]:occ[1]] = True
    ov = np.full(n, 0.9)
    ov[occ[0]:occ[1]] = 0.0
    ov[occ[1]:] = iou_after
    return episodes("s", ov, full, np.zeros(n, bool), np.ones(n, bool))


def test_recovered_episode():
    ep = occlusion_case(0.8)
    assert len(ep) == 1
    e = ep[0]
    assert (e["start"], e["length"], e["kind"]) == (40, 10, "full_occlusion")
    assert e["locked_before"] and e["recovered"] and e["frames_to_recover"] == 0


def test_lost_episode():
    e = occlusion_case(0.1)[0]
    assert e["locked_before"] and not e["recovered"]


def test_late_recovery_outside_window_is_not_counted():
    n, back = 100, 50
    full = np.zeros(n, bool)
    full[40:back] = True
    ov = np.zeros(n)
    ov[:40] = 0.9
    ov[back + 35:] = 0.9          # back on target only after 35 frames > 30-frame window
    e = episodes("s", ov, full, np.zeros(n, bool), np.ones(n, bool))[0]
    assert not e["recovered"]


def test_episode_at_video_end_is_skipped():
    full = np.zeros(60, bool)
    full[50:] = True
    assert episodes("s", np.full(60, 0.9), full, np.zeros(60, bool), np.ones(60, bool)) == []


def test_orr_vs_orr_all():
    # two episodes: tracker locked and recovered; tracker already lost before and not recovered
    rows = occlusion_case(0.8)
    lost = occlusion_case(0.1)[0]
    lost["locked_before"] = False
    s = summarize_episodes(pd.DataFrame(rows + [lost]))
    assert s["n_episodes"] == 2 and s["n_locked_before"] == 1
    assert s["ORR"] == pytest.approx(100)       # only episodes where it was on target before
    assert s["ORR_all"] == pytest.approx(50)    # all episodes
