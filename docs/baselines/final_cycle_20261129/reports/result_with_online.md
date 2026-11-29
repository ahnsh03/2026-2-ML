# Final environment sweep and online review

This report is generated from matched frozen artifacts. IoU and MAE use the 0–1 scale; an MAE of 0.03 means an average absolute error of 3 IoU percentage points.

## Decision

- Neural development promotion: **False**.
- Accepted new online pipeline: **True**; hierarchy: `none`.
- Online review candidate: `primary`. Family controls cannot replace the preselected primary after confirmation.
- Offline supported errors and review requests are not physical safety/visibility labels. Training admission remains a separate reviewed operation.

## Paired perception update

| Fixed endpoint | Marked-link macro IoU | Near supported-error rate |
|---|---:|---:|
| baseline_v6 | 0.6016 | 0.3299 |
| parent_r2 | 0.7149 | 0.1675 |
| RF3072 | 0.7141 | 0.1519 |
| GP3072 | 0.7139 | 0.1562 |
| Random3072 | 0.7152 | 0.1476 |
| selected | 0.7149 | 0.1675 |

The preselected endpoint changed marked-link macro IoU by **0.0000** versus r2. The paired condition-block 95% interval is [0.0000, 0.0000].
There is one optimizer seed per arm. The intervals are conditional on these fixed links; they are not new-city or repeated-training evidence. Neural evaluation uses canonical PNG inputs.

## Whole-frame quality and data review

| Frozen candidate | Q family / exported columns | Review family / exported columns | Supported-link MAE |90% interval coverage | Mean interval width |
|---|---|---|---:|---:|---:|
| primary | GP / 49 | RF / 49 | 0.0659 | 0.9679 | 0.3350 |
| GP_only | GP / 49 | GP / 69 | 0.0659 | 0.9679 | 0.3350 |
| RF_only | RF / 28 | RF / 49 | 0.0615 | 0.9965 | 0.3939 |
| parent_r2 | GP / 49 | RF / 49 | 0.0659 | 0.9679 | 0.3350 |
| previous_runtime | GP / 52 | RF / 74 | 0.0799 | 0.5538 | 0.2562 |

Exported input widths are shown. Fresh compiled candidates remove constant/unused fitted inputs only with an exact function-equivalence check; the previous-runtime reference retains its historical interface. Original fitting widths remain in each model record. Empty IoU unions remain undefined.

Review is evaluated in windows of 100 frames with a 10.0% budget and the same partial-window rule as online. All RGB selections were frozen before GT was attached.

| Candidate | Frames | Near events | Selected / found | Near recall | Window-only oracle bound | Utility recall | Random utility recall |
|---|---:|---:|---|---:|---:|---:|---:|
| primary | 1152 | 195 | 116 / 54 | 0.2769 | 0.4462 | 0.1907 | 0.1003 |
| GP_only | 1152 | 195 | 116 / 68 | 0.3487 | 0.4462 | 0.2241 | 0.1003 |
| RF_only | 1152 | 195 | 116 / 54 | 0.2769 | 0.4462 | 0.1907 | 0.1003 |
| parent_r2 | 1152 | 195 | 116 / 54 | 0.2769 | 0.4462 | 0.1907 | 0.1003 |
| previous_runtime | 1152 | 195 | 116 / 52 | 0.2667 | 0.4462 | 0.1862 | 0.1003 |

The preselected primary policy is `supported_utility` / `global`, beta=0.0, information fraction=0.0.
Model/policy comparisons and thresholds were selected on Dev/Cal before these results. A higher-scoring control is reported without being substituted. Quality fitting and review assessment approximate the native ROS JPEG90 domain; received JPEG is not recompressed online.

The previous deployed runtime is an additional frozen reference, evaluated on the same JPEG90 inputs. Replacement heads must also pass its prespecified quality/utility/near-recall retention guards. A native-trained historical head consuming JPEG is an operational shift diagnostic, not a newly trained candidate.

## RGB environment context

| Candidate | Weather classifier BA | SDK-hour lighting BA | Marking-presence BA | Cluster weather BA | OOD fraction |
|---|---:|---:|---:|---:|---:|
| primary | 0.9714 | 0.9873 | 0.9076 | 0.9401 | 0.0859 |
| GP_only | 0.9714 | 0.9873 | 0.9076 | 0.9401 | 0.0859 |
| RF_only | 0.9714 | 0.9873 | 0.9076 | 0.9401 | 0.0859 |
| parent_r2 | 0.9714 | 0.9873 | 0.9076 | 0.9401 | 0.0859 |
| previous_runtime | 0.9340 | 0.9537 | 0.8971 | 0.8724 | 0.2292 |

RGB classifiers and fit-derived cluster maps are different from SDK metadata. Illumination bins describe measured brightness, not clock accuracy. ROI bands are not semantic sky/road segmentations.

## Live observer

Actual CUDA test: **True**; actual simulator: **True**.
Received 11231 messages; scored 551 frames; saved 13 event clips.
Observer vehicle commands: **False**. Manual physical-wheel input test: `False`.

Primary counts describe the10minute Keyboard/Park ROS/weather-sweep endurance session; physical-wheel validation remains limited. Four separate bounded low-speed drives and their161scored frames/4clips have their own exact replay. No online GT accuracy or physical wheel input claim.

Separate low-speed driving session: 3276 received, 161 scored, 4 clips. These populations are not added to the primary-session counts above.
Live perception checkpoint SHA256: `c5ffd0fb2d500d858affca02cc3b107bd2ca995bde3b338ed64088146fcbbfa1`; review bundle: `bfff0480b64aafe8b722f4a9a4ff256e3585d606a0498f0f53d31553e1adcc97`.
This operational test identifies the actual runtime pair. It does not create additional GT accuracy evidence.

## Limits

- Controlled weather/hour sweeps on new same-map segments, with correlated frames and limited road diversity.
- Near/far are fixed image bands. Error labels use the frozen support/precision/recall definition; they do not establish physical visibility or safety.
- A recording gate requests review. Ground-truth joining, deduplication and training admission are separate offline steps.
- Actual RTX40 validation belongs to the teammate; this run does not claim that hardware test.

## Provenance

Frozen source commit: `c85040bd7324b9a483f8b359e2209aaa220507c1`. Frozen at `2026-11-29T02:07:25.255181+00:00`.

- freeze SHA256: `f47653e5dcbad5443ad9a6853e980d275bc58e7232c84e75c8608cf160881d51`
- neural SHA256: `3c5bdd91ee65bc0dadbaac748e984933cc9f310043d0481c441e955beb5e6af2`
- review SHA256: `0828013d2ab5c04c0e7b915628022f13c0de514fc175be1ad57bc4369beb46e7`
- decision SHA256: `673e58e2825873f95687d99fd3ed4405b1f2592f243d3570716d032757863bb3`
- online SHA256: `24d3bbfafa83e62fbe41358d582360bcc36c88a7b9fec88acba9fa6963ad727d`
