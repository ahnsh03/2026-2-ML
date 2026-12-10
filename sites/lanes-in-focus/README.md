# CURVE Showcase

The [public site](https://ahnsh03.github.io/2026-2-ML/showcase/) introduces scene selection with two camera frames, shows the online recorder, and follows a fixed review budget through retraining. Run `python3 -m http.server 8001 --bind 127.0.0.1 --directory dist` from this directory for a standalone preview. The Pages branch serves this directory’s `dist/` under `showcase/`.

## Evidence behind the page

- **Scene choice.** Cloudy dawn and Snowy midday use the camera images, baseline predictions and reference masks from the Paper motivation examples. The GP selected the dawn frame and skipped the snowy one. The [monitor recording](dist/assets/monitor/straight-drive.json) illustrates the online trigger.
- **Earlier study in the Results picker.** The 39 vs. 97 comparison is rounded precision per 100 reviews over 12,288 selections per method from 61,417 candidates. The MAE panel uses the two new drives (40,937 frames). [Review selections](dist/results/selection.csv) · [Estimation diagnostics](dist/results/quality-diagnostics.csv)
- **30 m study.** The headline uses independent selections on three pools of 15,000. The chart and daylight, twilight and night differences use the separate cumulative training runs from the same 30 m study. [Review counts](dist/results/range30/independent_selection.csv) · [Held-out scores](dist/results/range30/fixed_test_models.csv) · [Weather and time bands](dist/results/range30/fixed_test_18_environments.csv)
- **Prediction gallery.** The six selected examples, order, overlays and 30 m IoUs come from the [Paper scene manifest](../curve/retraining-scenes.json). The comparison pairs the baseline `15000-30M-BASE` with `20480-MV6-CUM-GP-R3-s18000`, trained on three rounds of GP-selected frames. The 30 m retraining chart uses a different final checkpoint. The [viewer records](dist/cases.js) carry the sample IDs and TP/FP/FN pixel counts. Each scene opens at a 50:50 split and can also be checked against the reference mask. [Checkpoint identities](../../docs/experiments/study-index/weights.csv)
- **Project scale.** The [study index](../../docs/experiments/study-index/README.md#morai-이미지-활용-규모) documents the 163,370 distinct camera images used across the project and the fixed test subset.

The earlier 20K gallery and its identities are preserved in the [original frame manifest](dist/assets/frame-evidence.json). Both editions can be staged for Pages with `python3 sites/stage_pages.py /path/to/pages-checkout` from the repository root.
