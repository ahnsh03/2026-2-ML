# CURVE Showcase

CURVE Showcase highlights three straight-road frames with gains of at least five percentage points in lane IoU for the cumulative GP checkpoint (GPr3) over the original m-v6 (baseline). Both models were measured against the same corrected lane ground truth. The aggregate lane IoU comes from the separate 2,160-frame fixed test. The [previous six-frame gallery](https://github.com/ahnsh03/2026-2-ML/blob/debaefb7f996dd48f702ebc0979398f939d4f3c7/sites/lanes-in-focus/dist/assets/frame-evidence.json) records the examples chosen before model comparison. Open the viewer in `dist/index.html#frames`. The original English layout is preserved in [the November archive](https://github.com/ahnsh03/2026-2-ML/tree/539c76e/sites/lanes-in-focus).

The [public site](https://ahnsh03.github.io/2026-2-ML/showcase/) is served from `showcase/` on the Pages branch. The previous `curve/` and `team/` addresses forward to it, including section links. To stage both editions, run `python3 sites/stage_pages.py /path/to/gh-pages-checkout` from the source repository root. CURVE Paper is published at `paper/` from `sites/curve/dist/`.

From this directory, run `python3 -m http.server 8001 --bind 127.0.0.1 --directory dist`. The site uses static HTML, CSS and JavaScript.

The [result tables](dist/results/) contain the CSV downloads for review counts, retraining scores and IoU estimation metrics.

The [frame manifest](dist/assets/frame-evidence.json) lists the sampling rule, corrected acquisition manifests, model hashes and per-frame TP/FP/FN. The [downloadable sample](dist/assets/curve-six-frame-sample.zip) contains the six evaluation-grid images and binary lane masks. The [checkpoint index](../../docs/experiments/controlled-202612/cumulative-weights.csv) identifies all four cumulative branches. The [recording evidence](dist/assets/monitor/straight-drive.json) identifies the perception model, review policy and saved camera frames in the demo.
