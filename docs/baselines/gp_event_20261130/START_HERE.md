# Confirmed r3 + GP event monitor

[Offline numerical report](README.md) · [English project-page brief](PROJECT_PAGE_BRIEF.md) · [Native operational evidence](operational_evidence.json) · [60-second real-time demo](videos/README.md)

![Continuous online demonstration](videos/poster.png)

The576-frame prospective same-map confirmation accepted r3 and its refit GP pair. The separate native5070Ti/26R1 checks verify RAM-only idle RGB, persistent review recording, termination after recovery, and exact retained-anchor replay. Actual human wheel testing and40-series hardware are not claimed.

The original event exit policy failed recovery; the historical failure is retained in operational evidence. The op2 correction keeps the frozen perception/GP and entry score, while narrowing only the temporal hysteresis band.

The completed [secondary18k replay control](full_budget_replay_ablation.json) reaches lane IoU0.74107, close to primary r3's0.74175. Added-bank benefit and GP selection superiority are **not established**. The primary remains fixed by latest-Dev selection; see the [registration scope](full_budget_replay_registration.json), [English interpretation](PROJECT_PAGE_BRIEF.md) and [comparison figure](figures/10_full_budget_replay_control.png).

[Final native checkout readiness](final_checkout_readiness.json) and [release verification](verification.json) record the completed checks. The observer is stopped, with inference/bridge services ready for a manual ROS launch. Actual human-wheel testing remains separate.

## Presentation assets

- `figures/`: PNG and SVG numerical figures;06 is measured speed/tracking, not a synthetic trajectory.
- `cases/`: RGB, real Semantic-derived GT, parent/child predictions, wide and grid composites; includes largest regression.
- [Native recording/recovery timeline](recording_recovery/11_native_recording_recovery.png): estimated quality, raw review utility and actual recording state.
- `online_screens/`: actual MONITORING → RECORDING → recovered MONITORING HUD.
- `videos/`:60s1280×72010fps real-time excerpt, English VTT, poster, source/timing hashes.
- [GP covariance-planning figure](GT_planning/12_GP_annotation_planning.png):model-implied latent uncertainty with no new GT labels; not a measured accuracy improvement.
- [Retained-anchor GT planning](retained_anchor_GT_planning.json):8planned labels from14existing triggers, with no new RGB recording or observed GT.
- `feature_ledger.csv`: selected-feature definitions and development diagnostics.

The immutable offline export's receipt covers its own files. Native proof and presentation assets have separate receipts; do not treat one receipt as a hash of the entire directory. Full original images, GT, optimizer state, source video and frame ledgers remain on the experiment volume.
