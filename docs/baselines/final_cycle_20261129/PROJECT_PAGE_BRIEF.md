# Learning-Based Perception Quality Estimation for a Data Flywheel

English content handoff for the project page. Numerical results refer to the frozen November 29 experiment; see the [full report](reports/result_with_online.md) for populations, controls and source hashes.

## Problem and approach

A perception model can produce unreliable lane predictions under changing driving conditions, while ground truth is unavailable during operation. We estimate whole-image lane IoU and identify frames worth reviewing from the front RGB image and the perception model's outputs. Saved frames enter an offline ground-truth and quality-assurance queue before retraining. Vehicle control stays with the simulator's driver.

We fix a nine-region image partition: the hood and left/right halves of four bands—upper top, upper bottom, far road and near road. These are geometric image regions. The selected vector contains 31 RGB descriptors, 14 perception-output statistics, one global top-entropy statistic and three near-minus-far relations. These 49 dimensions are shared by a Matérn-3/2 Gaussian-process quality regressor and a random-forest supported-error estimator. The quality head estimates global IoU; the error head prioritizes near errors, far errors and off-road false positives. The recording score is separate from an IoU threshold.

A separate RGB environment branch uses 400 histogram bins and eight photometric values. Classifier-assisted `photo12` features feed official e-means with 16 clusters and 20 passes. Clusters provide context and OOD logs. Validation selected global mean review utility, with zero uncertainty bonus and zero information quota. Offline Bayesian-optimization comparisons remain research diagnostics rather than a required online component.

## Controlled offline study

The study collected 16,798 valid front RGB frames across 432 weather/hour/link conditions: adaptation 192, development 48, calibration 48 and confirmation 144. Six weather presets and eight capture hours cover the adaptation and confirmation sweeps. Data roles use separate segments on the same simulator map. Confirmation contains eight geometry-selected frames per condition, totaling 1,152 frames.

RF, GP and quota-matched random selectors each admitted 3,072 new frames before their GT assessment. Each neural update started from the same r2 checkpoint and used the same full 31,121-frame replay, seed and 18,000-step budget. All three failed the prespecified development promotion gates, so r2 remains deployed. The new quality/review bundle passed its independent confirmation and prior-runtime retention guards.

| Frozen result | Value |
|---|---:|
| Original v6 / retained r2 marked-link macro IoU, canonical PNG | 0.60156 / 0.71493 |
| GP49 supported-link macro IoU MAE, JPEG90 approximation | 0.06589 |
| RF28 quality control MAE on the same population | 0.06146 |
| GP calibrated 90% interval coverage / mean width | 96.79% / 0.33499 |
| Near errors retrieved with 116 review slots | 54 / 195, or 27.69% |
| Window-constrained near-error oracle ceiling | 87 / 195, or 44.62% |
| Frame-weighted utility recall / matched random mean | 19.07% / 10.03% |
| RGB weather classifier / cluster weather balanced accuracy | 97.14% / 94.01% |

MAE uses the 0–1 IoU scale. Quality evaluation requires at least 50 GT lane pixels and averages road-level MAEs; this supported population contains 808 frames. Direct neural evaluation uses canonical PNG, while quality/review evaluation recomputes predictions and labels through a JPEG90 approximation. The RF quality control and GP-only review control remain visible in the report; neither replaces the preselected primary after the test.

## Native ROS operation

On RTX5070Ti and MORAI 26R1, a four-link low-speed demonstration traveled 122.67 m, scored 161 frames and saved four clips. Three trigger source frames occurred during logged steady driving and one during a transition. A separate ten-minute parked weather/hour sweep scored 551 frames and saved 13 clips. It includes a deliberate publication interruption and explicit camera ROS reconnection. Both sessions reproduce their original features, predictions and candidate selections exactly across all 712 processed frames.

The default observer samples at up to 1 Hz and records original-JPEG event clips at up to 10 Hz, with five seconds before and ten seconds after a trigger. Version-bound model artifacts, recording policies, source IDs, exports and replay receipts are preserved. [Execution guide](../../guides/온라인_녹화_실행.md)

A separate optional three-family ROS integration scored 176 frames and saved two primary clips, also with exact replay. The three successful sessions therefore total 888 scored frames and 19 clips; they are separate operating scopes, not a pooled accuracy experiment. [Five H.264 video previews](videos/README.md) and [contact sheets](figures/online_video_qa) are ready for page integration. Some full recording windows include weather changes and original-pose restoration; preserve those captions. All videos remain GT-pending. Browser playback and final public-page editing remain follow-up tasks.

## Scope and remaining work

These results cover correlated scenes on one map and one optimizer seed per retraining arm. Simulator error labels do not establish physical visibility or safety. Normal marked night support remains limited. The strict parked GameWheel test stopped after a native P-to-N change and slight roll, also reproduced without the observer. Human wheel/brake validation and actual RTX40 testing remain follow-up tasks.

GP49 was separately refitted after three fitting-constant glare features were removed; it tied GP52 on development. RF error inputs were projected from 52 to 49 with exact fitted-function preservation. GP uncertainty alone did not reliably identify near errors, so it does not increase the deployed review score. Selection-bank enrichment was observed, while additional neural improvement from this cycle's selectors remains unconfirmed.

Recommended page figures: [ROI and capture coverage](figures/collection_coverage), [feature audit](figures/feature_audit), [matched neural endpoints](figures/final_results/01_matched_perception_endpoints.png), [budgeted review](figures/final_results/03_windowed_data_review.png), [environment evaluation](figures/final_results/04_environment_context.png), [true-GT cases](figures/cases_selected), and [actual driving timeline](figures/online_driving).
