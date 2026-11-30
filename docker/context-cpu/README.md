# RGB context CPU backend

This image pins NumPy2.5.5, SciPy1.18.1 and OpenCV5.1 for the RGB-context descriptors used by the November30 offline study. It supports the existing40/50 perception profiles through the same pixel-aligned descriptor pack.

Build from the small context directory:

```bash
docker build -t ml-quality-context:np255-py312 docker/context-cpu
```

Mount the repository read-only, a corpus at `/data`, and an artifact directory at `/out`. The RGB manifest contains `sample_id`, corpus-relative `image`, and original `sha256` only.

```bash
docker run --rm \
  -v "$PWD:/repo:ro" -v /path/to/corpus:/data:ro -v /path/to/artifacts:/out \
  ml-quality-context:np255-py312 python -B \
  scripts/experiments/visibility_cycle_20261130/extract_RGB_environment.py \
  --bundle /repo/models/review/OFFLINE_BUNDLE \
  --RGB-manifest /out/RGB.jsonl --data-root /data \
  --input-transform capture-png-jpeg90 --output /out/environment.npz
```

Use `camera-jpeg-once` for original camera JPEGs. Pass the resulting pack to `score_offline_RGB.py --environment-pack` in the perception GPU environment. See the [experiment tools](../../scripts/experiments/visibility_cycle_20261130/README.md).

The base image digest and package versions are pinned. On the actual study host,16 images matched the fitting-backend histograms exactly and the480-image GT-free queue matched the host output exactly. Those are numerical-execution checks on opened data. Perception inference on actual40 hardware remains the teammate's verification task. The existing `rtx40` and `rtx50` image recipes are unchanged.
