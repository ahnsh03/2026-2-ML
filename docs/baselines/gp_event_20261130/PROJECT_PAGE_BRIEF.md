# Learning to review perception data without online ground truth

A simulator-based data flywheel for TwinLiteNet+ Medium. Nine fixed image regions supply selected appearance and prediction features. A Gaussian process estimates one whole-image lane IoU, while a separate GP predicts supported-error review utility. An event-only ROS observer retains original JPEG clips for later GT assignment and offline updates.

## Main results

The perception checkpoint and the GP/policies were chosen using development data and frozen before a new capture cohort. The prospective cohort contains576 frames: three same-map routes × six weather settings × four hours × eight frames. It is a new capture, not a new city. A100-frame Sunny13 content-edge audit favored the matched Semantic frame over nearby frames in all tested comparisons (median boundary cost0.556px versus1.847px). This checks content alignment only; sensor exposure timestamps are unavailable and all-weather GT correctness is not certified. The original perception-training trajectories can overlap these locations.

| Prospective same-map confirmation | Parent r2 | Development-chosen r3 |
|---|---:|---:|
| Supported road-macro whole-image lane IoU ↑ |0.68725|**0.74175**|
| Near-field supported-error incidence ↓ |55.21%|**28.47%**|

Paired weather/hour-block bootstrap for the lane-IoU gain: **+0.05450**,95% interval **[+0.04764,+0.06127]**. This interval describes the fixed roads and capture blocks, not uncertainty across cities or optimizer seeds. Primary evaluation uses a fixed JPEG-quality90 roundtrip of offline source images as an online-encoding approximation. Native received JPEGs are decoded once, without this extra roundtrip.

| Version-matched review on the576-frame cohort | GP default | RF diagnostic |
|---|---:|---:|
| Whole-image IoU MAE, equal road weighting ↓ |**0.03915**|0.04804|
| Weighted supported-error recall at10% window budget ↑ |18.45%|19.42%|
| Near-error recall ↑ |25.61% (42/164)|27.44% (45/164)|
| Near-error precision among58 selected frames ↑ |72.41%|77.59%|

The matched random100-draw reference averages10.16% weighted-error recall. Thus GP achieves about1.82× that reference. Weighted recall is not selection accuracy or the online recording rate. Offline FN/FP labels use at least50support pixels on the640×360 grid and recall/precision below0.8, an engineering review target rather than a physical-visibility standard. All576 frames have supported far-field errors (median supported far recall0.365), making the broader any-error precision uninformative here; report the near-error denominator explicitly. The windowed GT oracle reaches22.65% weighted recall under a looser no-audit constraint and is not deployable.

GP's90% empirical quality interval covers98.09% of supported confirmation values. This conservative result supports neither narrow uncertainty nor a safety guarantee. E-means uses photo12, which includes RGB-predicted weather/presence probabilities trained with simulator labels; this is classifier-assisted clustering, not unsupervised weather discovery. These clusters agree strongly with weather (AMI0.867), but their mapped lighting balanced accuracy is only0.576. Do not present clusters as reliable time-of-day labels or justify lower failure requirements for poor weather from this result.

## What the update demonstrates

Matched GP, random and GT-guided3072-image banks were trained from the same parent, with the same18,000-step budget and full31,121-image accumulated replay membership. The development winner was the random-selected child, fixed before prospective confirmation. It saw all34,193 unique new+replay members during training.

**The perception improvement is real on this cohort, but a causal advantage of GP selection over random selection was not established.** The matched GP child is0.00230 lower in confirmation lane IoU. The completed full-budget replay-only control also questions whether adding the3,072 images caused the parent-to-child gain:

| Secondary matched-budget control, same576 frames | Lane IoU ↑ | Near-error incidence ↓ |
|---|---:|---:|
| Accumulated replay only |0.74107|26.91%|
| Random bank + replay, primary r3 |0.74175|28.47%|
| GP bank + replay |0.73945|29.51%|
| GT-guided bank + replay |0.73976|28.82%|

The random-bank-minus-replay IoU difference is **+0.00068**, with a paired within-road block95% interval **[−0.00332,+0.00528]**. Thus the incremental value of the new bank is not established. Balanced-loss training on accumulated replay reproduces most of the parent-to-child improvement. All four arms share the parent, objective, total18k steps, batch size and one optimizer seed. The replay-only arm uses16replay draws per batch rather than8replay+8new, so original-data exposure is not matched and this is not a pure loss-only contrast.

The secondary analysis was registered after49conditions had been captured but before collection completion and primary outcome access. It cannot replace the frozen primary. On the latest raw Dev, r3 was better than replay-only: IoU0.51423 versus0.50918, near errors76/1152 versus105/1152. We retain the development-chosen r3 rather than selecting again on confirmation results. [Registration](full_budget_replay_registration.json) · [Secondary results](full_budget_replay_ablation.json)

## Uncertainty has a distinct role

The GP default provides whole-image IoU and a model-implied GT-acquisition criterion:

`information = 0.5 * log(1 + conditional latent quality variance / fitted residual-noise variance)`

Planned annotation anchors discount redundant covariance. No GT is observed online; no predictive mean or weights are updated during driving. A separate optional GT-audit mode may record uncertain normal scenes, tagged as annotation exploration rather than failure. It is disabled by default. Without enabling extra recording, an offline planner can also prioritize existing review anchors:8GT candidates were proposed from14retained triggers with zero new RGB files or observed labels. This is model-implied planning, not measured label efficiency.

On the latest Dev, the12-request conditional-information diagnostic did **not** outperform random label acquisition: MAE0.05202 versus random0.05190. Therefore acquisition is an implemented research interface, not a demonstrated label-efficiency gain.

## Online behavior and demo assets

The manual-driving ROS launch consumes native front-camera JPEGs and publishes status/debug images only. The driver keeps wheel and brake control. Idle RGB stays in a bounded five-second RAM buffer. Consecutive high review scores trigger original-image clips, with post-context and contiguous bounded segments during persistent errors. No online GT, weather/time SDK labels or automatic training admission is used.

The browser HUD shows estimated IoU, an empirical interval, GP uncertainty, raw review utility, and recording state. It displays current RGB and the last inference mask separately to avoid overlaying old predictions on a new frame. Quality inference targets2Hz; RGB display targets10Hz. Actual5070Ti native checks achieved about2Hz with accepted receiver-to-result P95about0.24s, zero idle RGB files, and exact replay of3parked/11driving trigger anchors. This excludes camera exposure and rejected results. The separate499.24m drive had zero cruising standstills,0.01378m/s speed SD and0.57261m maximum cross-track error. [Operational evidence](operational_evidence.json)

A separate low-speed research driver supplies the continuous demonstration route. Its vehicle control is not part of the user's observer launch. A recording-termination issue found in the first native check is retained as a failed check; an explicit operational hysteresis revision is evaluated separately from the frozen offline benchmark.

After teammate integration and the secondary training job, a final40-second native launch scored79frames at1.964Hz with P95 0.232s, zero idle image files and no vehicle-command publications. The observer is stopped at handoff; only inference and the ROS bridge remain ready. [Final checkout readiness](final_checkout_readiness.json)

## Figure and caption inventory

- `figures/01_pipeline`: GT-free online inputs, two GP roles, guarded offline update loop.
- `figures/02_development_training`:18k matched selector trajectories; development only.
- `figures/03_fresh_neural_confirmation`: prospective perception improvement and near-error incidence.
- `figures/04_fresh_review`: GP/RF/random review comparison at a fixed window budget.
- `figures/05_GP_quality_scatter`: estimated versus GT whole-image IoU.
- `figures/07_matched_GP_random`: the negative GP-minus-random neural-selection contrast.
- `figures/08_loss_replay_diagnostics`:2k loss/replay diagnostic, distinct from18k selection.
- `figures/09_development_feature_views`: latest-Dev feature-view decision.
- `figures/10_full_budget_replay_control`: matched-budget accumulated replay versus three added-data banks; incremental new-data benefit is not established.
- `cases/*_wide.png` and `cases/*_grid.png`: true paired RGB/GT/parent/child cases, including the largest regression. Red stoplines are shown but excluded from the lane IoU.
- `GT_planning/12_GP_annotation_planning`:fitted-GP correlation and hypothetical latent-variance reduction for the8planned labels; no new labels or mean updates.
- `recording_recovery/11_native_recording_recovery`: actual estimated-quality/review/recording telemetry, including normal recovery.
- `feature_ledger.csv`: every selected model/environment feature and its purpose.
- [Continuous real-time HUD video](videos/README.md), `figures/06_smooth_drive`, and [native operational receipts](operational_evidence.json).

## Public claims and remaining validation

The website can claim prospective same-map perception improvement, GT-free quality estimation, supported-error enrichment and functioning event-only collection when the corresponding operational receipts pass. It must distinguish those results from human wheel testing, actual40-series GPU reproduction, new-city generalization, GT reconstruction from ROS headers, and a proven active-learning advantage.

Further policy/model tuning requires a new confirmation cohort. The576frames are now opened evidence; neither threshold tuning nor the secondary control makes them an untouched future test set.

Internal completion: December4. English eight-minute presentation: December9. Public English project page submission: December13. The scientific result and limitations should remain visible together.
