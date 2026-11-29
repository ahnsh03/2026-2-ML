# Final-cycle experiment tools

Current deployment is identified by `models/catalog.json` and `models/online/current.json`. These research programs preserve older records; running a fitter does not adopt its output.

- `select_balanced_banks.py` reserves quality-fitting RGB frames before selecting matched RF/GP/random banks. `assess_training_banks.py` attaches GT only after those admissions are frozen.
- `choose_perception.py` and `verify_perception_backend.py` make the development/retention choice before confirmation. `prepare_views.py`, `select_review.py` and `compile_inputs.py` prepare version-matched heads. Compilation preserves the fitted function and its original training width.
- `freeze_confirmation.py`, `assess_neural.py`, `assess_review.py` and `decide_adoption.py` preserve the fixed primary/fallback hierarchy. A better-scoring test control cannot replace the primary.
- `publish_runtime.py` rechecks matched reports and adoption gates before copying inference artifacts. A neural-only promotion may coexist with the previous online runtime; diagnostic comparison heads have separate confirmation status.
- `audit_training_roles.py`, `audit_columns.py` and `feature_ledger.py` record source exclusions, cycling visits and column purpose. `summarize_search.py` reports equal-query offline BO diagnostics without changing a frozen model.
- `report.py`, `plot_results.py`, `plot_matched_training.py` and `export_cases.py` produce linked reports and correctly proportioned figures. Case masks are verified against true Semantic GT and frozen TP/FP/FN counts.
- `audit_recording_calibration.py` separates Cal label composition from physical normality. `plot_online.py` pairs the exact processed RGB population, model/policy and trigger timeline without presenting estimates as online GT.

The normal manual-wheel entry point is `./scripts/online.sh start`. Its observer does not drive. `./scripts/online.sh export` verifies the last stopped session's original event JPEGs and creates a GT-pending annotation/reprocessing index plus derived MP4s. `./scripts/online.sh replay` preserves its processed IDs, batches and runtime version. An explicit historical session path is optional. Recorded clips are not automatically admitted to training.

`drive_observer_demo.py` is a separate **26R1 low-speed research driver**, with no GT/sensor capture calls, for testing a running ROS observer. It reuses the bounded controller in `roi9_drive_20261126/collect.py`, requires a verified short route, fresh UDP telemetry and parked keyboard mode, and restores its starting state. It must not run during manual wheel driving. The included Windows relay uses245-byte Ego/59-byte command packets and inverts normalized left-positive steering once for26R1. It is not a MOLITComp3 steering profile. The GPU40/GPU50 profiles remain separate from these simulator controls.

The generated licensed MORAI SDK stays in the local external directory. The CPU-only `docker/simulator-sdk` image supports the SDK observer, condition controller and research driver; it does not require a perception GPU. Plans, raw frames, caches, complete training membership and experiment outputs stay on the local output drive.
