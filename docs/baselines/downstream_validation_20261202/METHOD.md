# Method and scope

**A Machine Learning Data Flywheel for Improving Deep Perception**.
The final decision and measured results are in [START_HERE](START_HERE.md). This file describes the implemented method and comparison design; it is not a website deployment.

## What the system does

During driving, ground-truth segmentation is unavailable. We run a fixed perception network and use its outputs together with image appearance to estimate one whole-image lane IoU. A separate review model ranks scenes that may be worth inspecting. The observer keeps recent RGB frames in memory and saves original JPEG clips only when its recording policy requests review. It sends no steering, throttle or brake commands.

The offline loop attaches paired labels, curates training data, retrains the perception network, and evaluates candidate updates. Changing the perception network also changes the quality target and output-derived features, so a new network requires a version-matched quality/review model and calibration. A weight update alone does not authorize an online deployment. Online clips remain GT-pending; automatic training admission is disabled.

## Image regions and features

We define nine fixed image regions for the installed camera: four upper regions, two far-road bands, two near-road bands, and a bonnet region. These are geometric image partitions, not semantic road/sky masks. Whole-image summaries and selected near-minus-far relationships supplement regional features. The partition does not require every region to supply every feature.

RGB features describe brightness, contrast, colour and local structure. Output-derived features describe lane support, confidence, entropy and disagreement with drivable predictions. The incumbent quality GP uses49 ordered features and predicts one whole-frame lane IoU; its review GP uses69 ordered features and predicts three offline error indicators. Report any new release's exact widths from its bundle manifest rather than assuming these numbers persist.

## Gaussian processes and uncertainty

The quality target is the white/yellow lane-union IoU. Standardized features feed a Matérn3/2 GP. Its posterior mean estimates IoU; a separately calibrated interval describes empirical predictive uncertainty. The interval is neither a safety guarantee nor necessarily a Bayesian credible interval under distribution shift.

Offline supported near-road error, far-road error, and upper/bonnet false-positive indicators are regression targets for the review GP. With weights `w=(1,0.25,0.5)`, the review value and its latent standard deviation are `wᵀμ` and `sqrt(wᵀΣw)`. The score is not a calibrated failure probability. The incumbent selected task-correlation parameter is zero, so its cross-task covariance does not establish learned near/far dependence. Its default ranking uses the posterior mean (`β=0`), not uncertainty as an automatic failure verdict.

An optional label-exploration mode uses quality-GP information value, `0.5 log(1+v_cond/σ_residual²)`. Conditional covariance discounts candidates similar to already retained anchors. This plans potentially useful GT acquisition without observing GT or changing model weights online. Earlier small label-budget experiments did not establish an accuracy advantage over random requests; present it as a model-implied exploration mechanism, not a proven annotation-efficiency gain.

## Environment grouping and offline optimization

RGB appearance groups can support environment-aware curation, but cluster IDs are not automatically weather or time labels. Simulator tags are offline evaluation references; they are not online inputs. Compact RGB/e-means cluster-specific IoU thresholds are research comparisons whose adoption depends on measured gains and missed-error guards. Two preceding fresh policy confirmations failed these guards, so their functional online implementation was not made the default.

Bayesian optimization is an offline hyperparameter-search experiment, distinct from online GP inference or information-based GT exploration. Earlier equal-query comparisons did not establish a consistent benefit. The present version-refresh recipe uses a fixed random search; do not attribute its gains to BO.

## What the new experiment tests

Seven perception-training arms share the same r3 parent, optimizer seed,30,000-step source execution and batch size8. Six arms admit2,560 new front-camera images and mix four new with four cumulative-replay images per update. The replay-only control uses eight old images. The full cumulative replay contains34,193 images:26,001 original training view-images plus8,192 earlier admissions.

Uniform-random admission is the main matched control for learned selection. Replay-only answers whether continued old-data optimization can explain a gain, but its old-image exposure and camera mixture differ. Same-GP common and cluster-specific cuts isolate conditional thresholds; RGB-balanced random and RGB-balanced risk isolate ranking within matched appearance quotas. The source pools are explicitly reopened prior policy experiments, not a blinded prospective annotation trial.

We choose a common checkpoint step using development data, seal the candidate, and evaluate all arms on the same newly captured grid: six weather states, 24 simulator hours, three short road segments and five uniformly selected frames per condition. Each weather/hour cell has equal weight, with equal supported-site means inside each cell. This prevents frequent or easy scenes from dominating a pooled score. Missing GT support is explicit, and original validation performance is checked separately.

The frozen common-step rule selected 10,000 updates. Every source execution completed 30,000 updates; the fresh comparison uses the exact 10,000-step snapshots for every arm. Each new-data snapshot consumed 40,000 new and 40,000 replay image draws and visited all 36,753 available rows. Replay-only consumed 80,000 old-image draws. The selected Uniform-random snapshot is the r4 neural development release. This is distinct from the independently bound online NN/GP runtime.

The GP refresh recipe was fixed before confirmation outcomes and executed only after the sealed NN passed. Its quality fit, calibration and within-family error-feature choice use historical roles with newly extracted outputs of the selected NN. The GP check reuses the same 2,160-frame NN-confirmation cohort; it is not a second independent test. No new threshold or hyperparameter was selected on those confirmation frames.

Uniform random samples from the already controlled 9,402-frame candidate pool, whose recorded hours are 01, 03, 05, 07, 13, 17, 19 and 23. It is not random sampling from an uncontrolled natural-driving stream. RGB balancing uses five frozen e-means appearance groups with four descriptors: bonnet brightness, upper brightness, bonnet dark-pixel fraction and upper dark-pixel fraction. The upper descriptors merge left/right upper-top measurements. Equal appearance quotas do not imply equal weather/hour quotas or human visibility.

New-bank dark-clock share is not the entire training mixture. Reconstruct actual optimizer draws to describe the mixture, and use image brightness only as an appearance diagnostic. Original replay rows lack explicit simulator-hour fields in the current training ledger; do not turn wall-clock timestamps or filenames into verified simulator time. None of these descriptive audits changes the frozen selections or gates.

## Limits to keep visible

The confirmation covers one simulator map, one training seed and three short fixed segments; it is not a real-road or safety study. The new NN evaluation segments are separated from declared incremental admission and development locations, not necessarily every original pretraining or GP-fitting location. Adjacent frames and three synchronized camera views are not independent scenes.

Raw Semantic GT can describe lane markings outside the driver's visible range. Therefore IoU and supported FP/FN targets do not settle human visibility or safety, especially at night. The supported error definition uses at least 50 pixels and a precision/recall threshold of 0.8 on the 640×360 count grid. On this new cohort, every frame of every model triggers the far-band error flag: its binary target is saturated. Consequently there are no joint raw-proxy-normal frames on this cohort, and its normal-scene false-request rate is undefined. The separate near FN/FP and upper/bonnet FP diagnostics must remain visible; the selected child's overall IoU gain does not improve every component.

Balanced offline curation can use existing below-trigger Capture Mode samples, so it is not automatically equivalent to the default event-only online candidate pool. Human-wheel testing and actual 40-series hardware verification remain separate team checks.

Keep three conclusions separate: better proxy-error retrieval, better perception after retraining, and successful native event recording. A result in one category does not establish the others.

## Related evidence

- [Previous r3 adoption and native event recording](../gp_event_20261130/START_HERE.md)
- [Earlier compact environment-policy comparisons](../compact_environment_20261201/START_HERE.md)
- [Nine-region definition and feature guide](../../guides/ROI와_특징추출.md)
- [Manual-driving observer launch](../../guides/온라인_녹화_실행.md)
