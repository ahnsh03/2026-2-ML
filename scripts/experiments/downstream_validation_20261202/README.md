# Downstream validation of environment-conditioned data selection

This study separates proxy-error retrieval from improvement after perception
retraining. All new-data arms start from the same reviewed r3 parent and retain
its full cumulative replay. Source images and Semantic masks remain external;
admissions reference them by immutable hashes.

`prepare_banks.py` compares incumbent GP review, same-GP common and clustered
IoU references, RGB-balanced risk/random and uniform random. It seals decisions
without loading candidate IoU/count arrays, then joins offline GT. Its sources
are explicitly reopened prior experiments, not a prospective annotation trial.
RGB-balanced arms can include below-trigger scenes; they are offline curation
controls rather than a claim about the current event-only logger.

`condition_evaluation` gives each weather/hour cell equal weight and each
supported site equal weight inside the cell. Missing support is explicit.
Frame-pooled IoU is secondary. JPEG evaluation roundtrips the native RGB before
letterboxing, keeps GT caches unchanged, and rejects reencoding received event
JPEGs. Original-pixel and transformed-input hashes are distinct.

Training, snapshot choice, all-weather/hour retention gates and the fresh
confirmation plan are frozen before the corresponding outcomes. Previous
opened results are development only. Exact source/configuration/model hashes
and detailed manifests remain in the local experiment volume. Online activation
requires a matching quality/review GP, calibration and native runtime checks.
A confirmed neural-only development release can be exported separately. This
study does not change the project website.

`choose_perception.py` selects one common checkpoint step across all seven arms
using development data. `assess_confirmation.py` evaluates that sealed choice
and all matched controls without selecting a replacement from fresh results.
Source executions finish 30,000 updates; the deployed snapshot can be earlier.
Available membership, selected-step exposure and full source execution are
recorded separately.

After a successful neural confirmation, export only the exact inference state:

```bash
PYTHONPATH=src:. python scripts/experiments/downstream_validation_20261202/publish_perception_release.py \
  --study "$STUDY_ROOT" --repo . --version "$PERCEPTION_VERSION" \
  --output "$STUDY_ROOT/reports/neural_publication.json"
```

The exporter recomputes neural guards, verifies the sealed choice, derives the
parent version from executed lineage, and rejects optimizer/RNG checkpoints.
It preserves `models/online/current.json`; exporting a neural release does not
deploy an old GP against new perception weights.

`plot_results.py` renders the fixed primary comparisons and checks the full
matched grid. `plot_spatial_tradeoff.py` is a post-confirmation descriptive audit
that separates near FN/FP from whole-image IoU and discloses the saturated far
flag. `plot_review_results.py` retains the fixed GP/RF results, interval widths
and an explicitly posthoc GT upper-bound diagnostic. None changes the sealed
choice or gates. They require the external study assets; the public handoff is
in [the evidence directory](../../../docs/baselines/downstream_validation_20261202/START_HERE.md).
