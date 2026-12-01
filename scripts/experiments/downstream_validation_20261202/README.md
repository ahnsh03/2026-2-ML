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
and detailed manifests remain in the local experiment volume. A new perception
release requires a matching quality/review GP and calibration; this study does
not change the project website.
