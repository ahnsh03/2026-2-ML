# CURVE Showcase

The [public site](https://ahnsh03.github.io/2026-2-ML/showcase/) introduces scene selection with two camera frames, shows the online recorder, and follows a fixed review budget through retraining. Run `python3 -m http.server 8001 --bind 127.0.0.1 --directory dist` from this directory for a standalone preview. The Pages branch serves this directory’s `dist/` under `showcase/`.

## Reading the capstone paper

The [web reader](dist/paper.html) opens in the same tab, including in mobile browsers that download PDF links. It renders the six pages as local SVGs. Tap a column to enlarge it or tap again to fit the page. The PDF button saves the [original file](dist/assets/curve-paper.pdf) for text selection and search.

To update the paper, replace `dist/assets/curve-paper.pdf` and run `python3 sites/lanes-in-focus/render_paper.py` from the repository root with PyMuPDF installed. This refreshes the pages, their order and the cache keys. Check the reader and the download before publishing the staged site.

## Evidence behind the page

- **Scene choice.** Cloudy dawn and Snowy midday use the camera images, baseline predictions and reference masks from the Paper motivation examples. The GP selected the dawn frame and skipped the snowy one. The [monitor recording](dist/assets/monitor/straight-drive.json) illustrates the online trigger.
- **Full-frame review.** The headline and the review-yield panel use 11,907 ÷ 4,827 = 2.47×. The 39 vs. 97 comparison is rounded precision per 100 reviews over 12,288 selections per method from 61,417 candidates. The MAE panel uses the two new drives (40,937 frames). [Review selections](dist/results/selection.csv) · [Estimation diagnostics](dist/results/quality-diagnostics.csv)
- **30 m study.** The separate 30 m review (2.75×) uses independent selections on three pools of 15,000. The retraining charts compare the 18-environment mean and each checkpoint’s weakest-four mean on a shared IoU scale. The label-budget table compares GP round two with random round three. Both checkpoints have the same four weakest environments (rainy, snowy, stormy and foggy nights). These results and the weather tab use the cumulative runs from the 30 m study. [Review counts](dist/results/range30/independent_selection.csv) · [Held-out scores](dist/results/range30/fixed_test_models.csv) · [Weather and time bands](dist/results/range30/fixed_test_18_environments.csv)
- **Baseline weaknesses in the abstract.** Rank the 18 conditions by baseline IoU and keep its lowest four fixed (rainy, snowy, stormy and cloudy nights). Their equally weighted mean is 28.64% for the baseline, 47.81% after random selection and 53.01% after GP selection at 9,000 labels. The Weather & time tab uses this fixed group. The Retraining chart ranks conditions separately for each checkpoint. [Per-condition scores](dist/results/range30/fixed_test_18_environments.csv)
- **Prediction gallery.** The six selected examples, order, overlays and 30 m IoUs come from the [Paper scene manifest](../curve/retraining-scenes.json). The comparison pairs the baseline `15000-30M-BASE` with `20480-MV6-CUM-GP-R3-s18000`, trained on three rounds of GP-selected frames. The 30 m retraining chart uses a different final checkpoint. The [viewer records](dist/cases.js) carry the sample IDs and TP/FP/FN pixel counts. Each scene opens at a 50:50 split and can also be checked against the reference mask. [Checkpoint identities](../../docs/experiments/study-index/weights.csv)
- **Project scale.** The [study index](../../docs/experiments/study-index/README.md#morai-이미지-활용-규모) documents the 163,370 distinct camera images used across the project and the fixed test subset.

The earlier 20K gallery and its identities are preserved in the [original frame manifest](dist/assets/frame-evidence.json). Both editions can be staged for Pages with `python3 sites/stage_pages.py /path/to/pages-checkout` from the repository root.
