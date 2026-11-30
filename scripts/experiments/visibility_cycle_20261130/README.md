# Visibility-aware review experiments

[Results, scope, and figures](../../../docs/baselines/visibility_policy_20261130/START_HERE.md) · [Experiment record](../../../docs/experiments/가시성_환경조건부_검수_20261130.md)

The perception checkpoint and nine-region geometry remain fixed. Whole-frame IoU estimation, review targets, offline ranking, and a live recording operating point are separate interfaces. No tool here automatically adds a selected image to training or promotes an offline candidate to the online pointer.

## Target and experiment chain

1. `register_capture_roles.py` records accepted Capture Mode RGB/Semantic/Depth/Instance references and their roles. Primary evaluation uses five spatially uniform frames per condition; `--all-accepted` is a separate temporal diagnostic population.
2. `extract_dense_review.py` preserves fixed-NN masks, original GT, raw counts and RGB/GT contrast seeds. `augment_tolerant_targets.py` retains original counts and adds matching-radius controls.
3. `augment_coherent_targets.py` constructs the named RGB/GT visibility proxy. FN uses supported retained GT; FP keeps all GT. Unknown FN support does not become a normal/negative label. This is not human visibility ground truth.
4. `fit_named_review_gp.py`, `extract_component_quality.py`, and `fit_component_gp.py` keep train labels separate from inference features. Component GP labels are unmatched prediction fractions against all GT.
5. `freeze_policy.py` / `assess_frozen_policy.py` preserve the first component-GP experiment. Its rejected confirmation is not rewritten. `freeze_offline_priority.py` / `assess_offline_priority.py` define a separate prospectively frozen, FN/FP-balanced offline-priority experiment on new locations.

Original frame GT/counts and whole-frame white/yellow IoU remain available. These tools do not calculate runtime ROI IoUs.

## Score a packed GT-free review queue

`select_offline_priority.py` reads only RGB/model descriptors, component geometry, IDs and pixel hashes. Counts, labels and simulator weather/time are not prediction inputs. It selects the same 10% window budget with the seeded audit reserve used in evaluation.

```bash
PYTHONPATH=src:ros/src/data_collection/src:. python \
  scripts/experiments/visibility_cycle_20261130/select_offline_priority.py \
  --bundle /path/to/offline-bundle --pack features.npz --schema schema.json \
  --environment environment.npz --components components.npz --output new_queue
```

An accepted release must include its bound `offline_acceptance.json`. Research candidates require explicit `--experimental`; this does not authorize live recording. Outputs are `queue.jsonl`, numerical predictions and a source receipt. The priority is unbounded and is not a calibrated failure probability.

## Score original RGB without labels

The RGB manifest accepts **only** `sample_id`, `image` and the original image `sha256`. Image paths resolve inside `--data-root`. Semantic masks, weather, time, position and GT filenames are absent from this interface.

```json
{"sample_id":"frame_0001","image":"frames/front_0001.png","sha256":"<original image SHA-256>"}
```

For a Capture Mode PNG, declare `capture-png-jpeg90`: decode and perform the same JPEG90 roundtrip used during fitting. For an original camera JPEG, declare `camera-jpeg-once`: decode once, without another JPEG conversion. Both paths require the fixed front1280×720 geometry.

The context histogram fitting backend used NumPy2.5.5. A different NumPy version can move hue values across histogram-bin boundaries even when decoded pixels and core features agree. Conditional RGB scoring therefore requires a matched histogram backend. The [pinned CPU context image](../../../docker/context-cpu/README.md) supplies the matched backend for both GPU profiles. The CPU-only extractor below checks the bundle's reference version, reads RGB only, and produces a pixel-aligned pack:

```bash
PYTHONPATH=src:ros/src/data_collection/src:. python \
  scripts/experiments/visibility_cycle_20261130/extract_RGB_environment.py \
  --bundle /path/to/offline-bundle --RGB-manifest RGB.jsonl \
  --data-root /path/to/data --input-transform capture-png-jpeg90 \
  --output environment.npz
```

Run the following in the perception GPU environment with the same image/pack paths mounted. It performs NN inference, extracts the69 summary features and26 features per predicted-near component, then scores the offline queue:

```bash
PYTHONPATH=src:ros/src/data_collection/src:. python \
  scripts/experiments/visibility_cycle_20261130/score_offline_RGB.py \
  --bundle /path/to/offline-bundle \
  --perception-release models/perception/m-v6-r3-20261130 \
  --RGB-manifest RGB.jsonl --data-root /path/to/data \
  --input-transform capture-png-jpeg90 --environment-pack environment.npz \
  --output new_RGB_queue
```

Use `--experimental` for an unaccepted research bundle. A common-reference bundle can omit the external pack because its ranking does not use RGB cluster assignments; its context output must still disclose a different histogram backend. A conditional bundle refuses that mismatch. The raw-RGB interface preserves extracted inputs and NN mask bits for later GT joining and replay, without copying images.

Numerical replay on opened development images is an inference-parity check. It is separate from the new-road selection evaluation and from measured live event-clip performance. The current online observer remains documented in [the launch guide](../../../docs/guides/온라인_녹화_실행.md).


## Publish a confirmed offline bundle

`publish_offline_priority.py` requires the prospective freeze, completed assessment, passed gates and full raw-RGB decision parity. It copies only the selected bundle's immutable artifacts into a **new** directory under `models/review`, writes `offline_acceptance.json`, and leaves the online catalog/current pointer unchanged. An inconclusive or rejected candidate cannot be published by this command. Reusing the existing quality/review GP pair avoids duplicating its weights.

The final480-image geographic confirmation produced no accepted candidate: all three GP policies selected the same48 IDs and recovered25/28 proxy-positive images, with only3 near-FP cases. No new bundle was released. The existing deployed operating point remains a provisional review-request policy; physical visibility truth was not established.

`render_published_evidence.py --evidence docs/baselines/visibility_policy_20261130 --output /path/to/new_figures` reconstructs five aggregate figures from the published JSON files. It requires NumPy/Matplotlib in the research Python environment, reads no raw images or model weights, validates the assessment binding, and preserves previous outputs. Qualified RGB/GT illustrations and their original hashes are listed separately in the published evidence directory.
