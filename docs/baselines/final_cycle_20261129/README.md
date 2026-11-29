# Final balanced environment sweep and online recording — 2026-11-29

**Same-map, fixed-primary confirmation on RTX5070Ti. This index separates selection enrichment, neural retention, review adoption and operational ROS evidence.**

Current runtime: **`final-cycle-20261129`**, perception **`m-v6-r2-20261128` retained**.
New review pipeline accepted: **True**. Frozen fallback: `none`.

[한국어 실험·결정·다음 단위](../../experiments/최종_환경스윕과_온라인녹화_20261129.md) · [Generated result with actual live evidence](reports/result_with_online.md) · [Exact frozen adoption decision](reports/adoption_decision.json) · [Simple manual-wheel commands](../../guides/온라인_녹화_실행.md)

[English project-page content handoff](PROJECT_PAGE_BRIEF.md) summarizes the current method and results without turning diagnostic controls into adopted models.

## Fixed data roles

| Role | Successful conditions | Raw front RGB frames | Evaluation/fit role |
|---|---:|---:|---|
| adaptation | 192 | 7413 | 4 links; 1,152 quality-only frames excluded from NN banks |
| development | 48 | 1928 | 2 links; 384 evaluation frames |
| calibration | 48 | 1894 | 2 links; 384 fresh frames plus historical Cal |
| confirmation | 144 | 5563 | 3 links; 1,152 evaluation frames |

Weather presets: sunny/cloudy/foggy/storm/rainy/snowy. Adapt/confirmation hours:05,06,07,10,13,16,18,21. Dev/Cal use 05,07,13,21. Conditions receive equal frame budgets. Raw sources and failed attempts remain local.

Confirmation RGB quality rejection affected 17 entire conditions before GT/model outcomes were opened. The same frozen conditions were resampled after simulator/camera recovery. No model, threshold or metric gate was changed. [Recovery](reports/camera_failure_recovery.json) · [Original rejection receipts](collection/rejected_RGB_conditions.json) · [Transport recovery](reports/confirmation_transport_recovery.json)

The confirmation sample is at least 62.26 m from quality-fit positions and 46.23 m from recorded original NN-training ego positions. This does not prove independent FOV, full replay geography or new-city generalization. RGB/Semantic content alignment is supported on sunny13 moving samples only.

## Matched neural updates

RF/GP/random each add 3,072 frames from the same 192 conditions, start at the same r2 endpoint and keep all 31,121 replay frames. Each has 18,000 steps, batch 16 (new 4/replay 12), same seed 291129 and about 1.1 GPU-hours. All three failed the prespecified Dev improvement/near-error guards, so r2 was selected before confirmation. Test controls cannot replace that choice.

| Frozen endpoint | Marked-link macro IoU | Near supported-error rate |
|---|---:|---:|
| baseline_v6 | 0.60156 | 0.32986 |
| parent_r2 | 0.71493 | 0.16753 |
| RF3072 | 0.71406 | 0.15191 |
| GP3072 | 0.71394 | 0.15625 |
| Random3072 | 0.71521 | 0.14757 |
| selected | 0.71493 | 0.16753 |

Post-admission bank GT utility: RF 0.55005, GP 0.55021, random 0.49813. This is 49% bank selection enrichment, not 10% review performance or proof of downstream neural gain. [Bank analysis](reports/training_bank_GT_diagnostic.json) · [Matched execution](training/matched_execution.json) · [Training-role audit](reports/training_roles.json)

## Whole-image quality and review

| Fixed candidate | Q/error exported widths | Supported-link IoU MAE |90% coverage | Near recall | Utility recall |
|---|---|---:|---:|---:|---:|
| primary | GP49/RF49 | 0.06589 | 0.96788 | 0.27692 | 0.19066 |
| GP_only | GP49/GP69 | 0.06589 | 0.96788 | 0.34872 | 0.22412 |
| RF_only | RF28/RF49 | 0.06146 | 0.99653 | 0.27692 | 0.19066 |
| parent_r2 | GP49/RF49 | 0.06589 | 0.96788 | 0.27692 | 0.19066 |
| previous_runtime | GP52/RF74 | 0.07987 | 0.55382 | 0.26667 | 0.18624 |

Q uses whole-image IoU;  near/far/FP/FN are offline diagnostics and supported-error review targets. Online GT/ROI IoU is not computed. A low IoU or review score is not a physical safety/visibility label.

The GP49 candidate is a separate compact-view refit after removing 3 fitting-constant glare columns;  it ties GP52 on Dev and wins the smaller-width preference. Its final export is49 to 49(no further pruning). The RF error head alone projects 52 to 49 unused fitted inputs with exact mean preservation. This is not equivalence to the historical native-trained52/74 bundle. All row populations, interval widths, per-road results, random100 review and window-oracle limits are in [the full assessment](reports/review_confirmation.json). No superior test control was substituted for the frozen primary.

[Column-level intent and Dev evidence](../../guides/ROI와_특징추출.md) · [Deployed/candidate audit binding](features/deployed_audit_binding.json) · [Teammate feature-history audit](reports/teammate_feature_history_audit.json) · [BO query diagnostic](reports/bo_query_diagnostic.json)

Environment input is separate: 400 histogram bins(min-intensity/contrast/hue/saturation × 10 ROI/global nodes ×10 bins)+8 photometric values. photo12 is classifier-assisted 6 weather + 2 presence probabilities and 4 photometric summaries;  lighting 3 is logged separately. e-means K16 / 20 passes is context, not proof of fully unsupervised weather discovery. Primary review remains global mean utility,β=0, information fraction=0 unless the frozen policy explicitly says otherwise.

## Actual ROS and recording

Actual RTX5070Ti/native26R1 ROS: **11,231 received messages, 551 scored frames, 13 event clips**.
Exact processed-batch replay: **passed**, feature max difference **0.0**, prediction max difference **0**.
The observer emits no vehicle commands. Separate bounded low-speed research drives actuate the simulator. The strict parked GameWheel check was stopped by P→N/roll, also reproduced without observer or condition control. No standstill threshold was relaxed;  sustained physical-wheel validation requires a driver/brake setup. Original JPEG clips and MP4 s remain on the local experiment volume;  export indexes are GT-pending and not automatically admitted to training.

Separate driving session: 4 bounded links,161 scored frames/4 clips; 3 trigger sources fall inside logged steady-drive intervals and 1 inside a transition. Those 4 clips are not counted as the 10 minute parked-session clips above. [Driving phase audit](reports/actual_driving_trigger_phases.json) · [Driving exact replay](reports/actual_driving_exact_replay.json)

[Actual runtime/counters](reports/actual_online.json) · [Sealed exact replay](reports/actual_online_exact_replay.json) · [Clip/export hashes](reports/actual_online_exports.json) · [Limited wheel-mode check](reports/wheel_mode_invariance.json) · [Code validation](reports/code_validation.json)

## Actual video assets for the project page

[Five H.264 previews and captions](videos/README.md) are included for direct team handoff. They preserve the original clip duration and frame count, use yuv420p with a faststart index, and add no audio or generated imagery. Browser playback itself remains to be checked during page integration.

The [video QA receipt](reports/online_video_qa.json) verifies all 19 source MP4s and 2,243 original JPEGs across the three successful sessions. [First/middle/last contact sheets](figures/online_video_qa) expose weather and original-pose transitions in some pre/post recording windows. A trigger occurring during steady driving does not make the entire clip a single-condition experiment. These videos are operational examples with GT pending, not new accuracy evidence. Source clips, frozen models, policies and adoption results are unchanged.

## Figures for slides and project page

PNG and SVG scientific figures preserve aspect ratio;  use full 16:9 frames without cropping true GT panels. Model outputs and true Semantic GT are explicitly distinguished.

| Folder | Content / interpretation |
|---|---|
| [Collection coverage](figures/collection_coverage) | Actual balanced conditions and ROI9 examples |
| [Matched training](figures/matched_training) | Bank enrichment and actual18 k-step traces;  training losses are not held-out accuracy |
| [Feature audit](figures/feature_audit) | Same-r2/JPEG90 Dev comparison and conditional permutation;  no individual causal-necessity claim |
| [Final results](figures/final_results) | Matched neural controls, Q/intervals, finite-budget review, environment and uncertainty |
| [True-GT cases](figures/cases_selected) | Preselected retained-r2 source frames with verified native Semantic GT |
| [Rejected RF Dev cases](figures/development_rejected_RF_comparison) | Same-frame r2/RF comparison;  development evidence only |
| [BO research](figures/bo_research) | Equal-query offline search;  no adopted parameter change or wall-clock claim |
| [Actual online timeline](figures/online_actual) |10 minute parked/weather sweep: estimated quality and requests, not GT accuracy |
| [Actual driving timeline](figures/online_driving) | Separate4 link drive/161 frames/4 clips;  transitions retained |

## Provenance and remaining checks

[Projection receipt](projection_receipt.json) records original and published SHA256. JSON projections redact private paths and selected-ID ledgers;  therefore their bytes can differ from frozen originals cited by reports. Numeric metrics, model identities and original source hashes are preserved. Do not run original-byte validators against the redacted projections.

One optimizer seed, same-map correlated scenes, sparse normal marked night support and image-band error definitions limit conclusions. Actual RTX40 verification belongs to the teammate. Human wheel-driving, longer interruption/reconnection tests, clip GT/visibility QA and a fresh matched retraining cycle remain separate follow-up work.

The 10 minute session includes a deliberate native publishing interruption: maximum scored-source gap **38.20 seconds**, one sequence reset, explicit camera ROS Connect, same observer recovery. This is not automatic simulator reconnection or rosbridge crash recovery. [Gap and reconnect](reports/actual_ros_gap_final.json) · [Reconnect receipt](reports/actual_ros_reconnect_result.json)

[Packaged three-family GPU smoke](reports/packaged_family_smoke.json) checks one RGB example only; it is separate from the two actual ROS sessions.

Optional `--compare` native ROS integration: **176 frames, three families, no inference skips, finite outputs and exact replay**. Its 471-column source union does not change the default49-column heads. This extra180-second run has no GT accuracy claim and is separate from the two main sessions. [Receipt](reports/actual_three_family_ROS.json) · [Actual partial condition schedule](reports/three_family_condition_scope.json) · [Primary timeline with all-family scoring](figures/online_compare) · [Source hashes](supplemental_runtime_receipt.json)
