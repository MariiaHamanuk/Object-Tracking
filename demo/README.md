# Demo: truck-16

`truck16_demo.gif`: LaSOT truck-16, frames 6080–6320 (dev split), shown at ~15 fps, every 2nd frame.

- green: ground truth (hidden while the target is fully occluded)
- red: OSTrack
- blue: OSTrack + V-JEPA relocation (final configuration)

The truck drives behind a news banner (frames 6116–6170). OSTrack stays on the banner and is lost
for ~100 frames (IoU ≤ 0.03). The V-JEPA candidate is verified by OSTrack and the tracker jumps back
to the truck right after it reappears (IoU 0.84–0.95).

This is one of the videos where the method helps. On the 240-video holdout only 41 videos change at
all (23 better, 18 worse), see the main README.

Rebuild (streams 241 frames from HuggingFace, ~1 min):

```bash
python demo/make_demo.py
```

`truck-16_ostrack.txt` and `truck-16_ostrack_vjepa.txt` are the predicted boxes (x, y, w, h per frame)
from the dev run on Kaggle (`notebooks/kaggle_trackers.ipynb`).
