# CURVE · interactive frame viewer

The English team-site layout pairs six straight-road examples with the original m-v6 (baseline), the corrected lane GT and the final cumulative GP checkpoint (GPr3). Open the viewer in `dist/index.html#frames`. The original English layout is preserved in [the November archive](https://github.com/ahnsh03/2026-2-ML/tree/539c76e/sites/lanes-in-focus). The [main CURVE research page](https://ahnsh03.github.io/2026-2-ML/) has the full study.

The [public site](https://ahnsh03.github.io/2026-2-ML/curve/) is served from the `curve/` subdirectory on the Pages branch. To refresh it, copy this `dist/` tree there. Publish [the redirect](previous-url.html) as `team/index.html` to keep previous section links working. The root research page uses its own source in `sites/curve/dist/`.

From this directory, run `python3 -m http.server 8001 --bind 127.0.0.1 --directory dist`. The site uses static HTML, CSS and JavaScript.

The [frame manifest](dist/assets/frame-evidence.json) lists the sampling rule, corrected acquisition manifests, model hashes and per-frame TP/FP/FN. The [downloadable sample](dist/assets/curve-six-frame-sample.zip) contains the six evaluation-grid images and binary lane masks. The [checkpoint index](../../docs/experiments/controlled-202612/cumulative-weights.csv) identifies all four cumulative branches. The [recording evidence](dist/assets/monitor/straight-drive.json) identifies the perception model, review policy and saved camera frames in the demo.
