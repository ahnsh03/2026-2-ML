# Project-page revision handoff

This unit prepares evidence and content. The website itself was not edited or published. Keep the existing **Lanes in Focus** identity and the agreed project title. Finish the English page and presentation assets by **December 4**; the English eight-minute presentation is December 9 and the public project-page submission is December 13.

## Suggested lead and abstract

**GT-free quality estimates, event clips, and tested perception updates.**

We built a quality monitor for a lane-marking segmentation network and a versioned offline retraining loop. A Gaussian process estimates whole-frame IoU from nine-region image and prediction features, while a separate review model ranks scenes for inspection. In a controlled same-map evaluation spanning six weather states and all 24 hours, the latest retraining update improved equal-condition lane IoU from **0.7351 to 0.7523**. Under a fixed 10% review budget, its matched GP recovered **20.72%** of weighted proxy errors, compared with **10.04%** for random selection. Seven matched training arms show that appearance balancing and learned error mining do not improve overall IoU beyond pool-uniform random admission; near-error outcomes reveal a different tradeoff. Native ROS monitoring, event-only recording and explicit version binding connect the online observer to offline labeling and retraining. Human visibility and broader generalization remain open validation tasks.

## Recommended page sequence

1. Explain why an operating system has no GT, and why a review request needs later labeling. Use [the four-block pipeline](figures/00_system_pipeline.svg).
2. Show the fixed nine-region partition and summarize the exact GP inputs: quality49, review69. The GP predicts one whole-image IoU; ROI counts are offline auxiliary targets. Link [the method](METHOD.md) and the release manifests instead of implying 9 separate online IoUs.
3. Show the evaluation design before the headline numbers: **6 weather × 24 hours × 3 short segments × 5 frames = 2,160 frames**. Give each weather/hour cell equal weight. Use [input coverage](figures/08_RGB_siteA_inputs.png), [condition heatmaps](figures/04_weather_hour_heatmaps.svg) and [weather/hour marginals](figures/05_weather_and_hour.svg).
4. Present the matched retraining result and its controls. Use [the seven-arm comparison](figures/03_matched_retraining.svg) and [the spatial tradeoff](figures/13_spatial_tradeoff.svg). The sealed Dev choice is **UniformRandom**, not the best-looking control chosen after confirmation.
5. Show GP/RF quality and budgeted retrieval on the same NN version: [comparison](figures/09_GP_RF_quality_and_review.svg), [hour diagnostics](figures/10_quality_and_requests_by_hour.svg). Use the explicit Q/E input widths; the error-feature views are not identical between families.
6. Provide a weather selector or paired image slider using [the verified frame index](frame_index.json). Preserve the 16:9 image ratio and show per-example IoU and GT. Fixed sunny-day examples can decline slightly; retain them alongside improvements.
7. Add the native demonstration with its exact NN/runtime identity, then state limits and link code, models and reproduction instructions. Use [the claims ledger](CLAIMS.md) when editing text.

## Updated native assets

The accepted runtime is **gp-downstream-20261202**, pairing **m-v6-r4-20261202** with **GP Q49/E69**. The parked-camera test accepted943 predictions at1.997Hz, receiver-to-accepted-result P95 **0.2384s**, idle dataset RGB files0, nine bounded segments and six continuations. All nine retained anchors replayed with zero feature/prediction/acquisition difference. See [native acceptance](reports/native_validation.json). Human-wheel and actual40-series tests remain separate.

Use [the new60-second r4 HUD video](videos/native_r4_HUD_stationary_60s.mp4), [English subtitles](videos/native_r4_HUD_stationary_60s.vtt), [active review screenshot](videos/native_r4_active_review.jpg), and [monitoring poster](videos/native_r4_monitoring.png). The video is1×,1280×720/8fps, with the car parked and a separate weather-only controller. It starts during stored post-event context and returns to monitoring at about11.6s. It does not show driving or online GT. The presentation HUD recording intentionally includes idle display frames, separately from the event-only dataset logger. [Media receipt](videos/native_r4_HUD_stationary_60s.json) preserves its source/trim hashes.

## Numbers and their interpretation

| Comparison | Measured result | Interpretation |
|---|---|---|
| r3 → r4 | 0.73514 → 0.75233 | +1.719 IoU percentage points on the new equal-condition cohort |
| Old-data-only → new-data random | 0.74220 → 0.75233 | +1.013 points at equal optimizer/image-draw budget; replay exposure and camera mixture differ |
| Existing GP-ranked admission | 0.75064; 329 near-error frames | Lower whole-image IoU but fewer near-error frames than random admission, which has386 |
| RGB-balanced random / risk | 0.75125 / 0.74887 | No demonstrated overall advantage over uniform random; do not call balancing a proven gain |
| r4 GP / RF quality MAE | 0.04133 / 0.04253 | Both predict the r4 target using49 quality inputs; GP is the user-directed default |
| r4 GP / RF weighted recall | 20.72% / 19.68% | Windowed10% review budget; not precision or live recording fraction; E69/E49 views differ |
| r4 GP interval90 | 97.41% coverage; mean width0.3890 | Conservative, broad intervals; coverage alone is not evidence of sharp uncertainty |
| Original v6 → r4 | 0.48180 → 0.75233 | Descriptive cumulative version history; several training/data updates, not a GP-selection causal gain |

The same-source paired hour-block interval for random admission minus replay-only is **[+0.915, +1.108] IoU points**. It conditions on three fixed simulator sites, not independent cities or repeated training seeds. [Version history](figures/07_perception_version_history.svg) and [matched controls](tables/matched_results.csv) answer different questions.

## Asset rules

- [frame_index.json](frame_index.json) contains **12 predetermined SiteA examples**, all six weather states at01/13h, each condition's middle primary frame. The full36 examples and native Semantic source files remain on the experiment volume. No best/worst case search determined the public subset.
- Each display layer is **640×360**. Preserve `aspect-ratio: 16 / 9`; align RGB, GT and masks without stretching or cropping them independently. These display PNGs are not the native-resolution inference inputs.
- GT masks use black background, white lane paint, yellow lane paint and red stopline. The primary white+yellow union excludes red stoplines. Derived error overlays use **mint TP, coral FP, purple FN**, as specified in the index. Each layer was checked against scored TP/FP/FN counts and its own frame's GT.
- [Complete head/weather/hour table](tables/all_heads_weather_hour.csv) and [site-specific table](tables/all_models_heads_sites_weather_hour.csv) retain unsupported-class cells as undefined. Do not convert missing GT support to perfect IoU or zero error.
- Keep SVGs for responsive charts and PNGs for slide export. Figure13 is explicitly post-confirmation descriptive and does not alter the predeclared selection or acceptance gates.
- The existing r3 driving video in [the media index](existing_media_index.json) remains historical engineering evidence. Never relabel it with r4 accuracy, r4 thresholds or a new NN identity. The existing site source snapshot is retained to verify that this unit did not edit the website.

## Limits to keep next to results

The study uses one optimizer seed, one simulator map and three short segments, approximately32m per planned segment. The new confirmation separates declared incremental admission/Dev locations, not every original pretraining or historical GP-fitting position. The admission pool was reopened from earlier experiments and already contains a controlled weather/hour grid. Balanced offline curation can use below-trigger samples; it is not automatically equivalent to the online event-only candidate stream.

All2,160 frames trigger the raw far-band error flag for every model. That binary target is saturated, leaving no joint proxy-normal frames for a false-request-rate estimate. Raw Semantic GT is not human visibility or safety truth. Report the selected child's **near FN347→314, near FP83→84 and upper/bonnet FP41→74**, rather than claiming every error type improved. All six weather marginals and all24 hour marginals improve, but74 of432 site/weather/hour cells decline.

The GP refresh recipe was frozen before confirmation and fitted on historical fit/Cal/Dev roles with exact-child outputs. Its test uses the same2,160 frames as the NN check, not a second independent cohort. Current and child GP targets differ with NN predictions. GP uncertainty plans optional future GT requests; neither online GT updating nor an advantage in annotation efficiency has been established. e-means groups are appearance groups, and BO remains an offline experiment without a consistent demonstrated gain.

## Suggested eight-minute English allocation

| Time | Content |
|---|---|
| 0:00–0:50 | Problem: no GT while driving; review requests versus verified failures |
| 0:50–1:50 | Online/offline pipeline and event-only recording |
| 1:50–2:40 | Nine-region features, GP quality and uncertainty roles |
| 2:40–3:40 | Equal-weather/hour evaluation and matched training controls |
| 3:40–5:00 | NN update, random/replay controls and near-error tradeoff |
| 5:00–6:10 | GP/RF point accuracy and budgeted retrieval |
| 6:10–7:05 | Version-labeled native demonstration |
| 7:05–8:00 | What worked, what did not, and remaining validation |

안승현 coordinates final identities/numbers and the English story. 손재호 can implement image comparisons, captions and visibility-case presentation. 장원태 can independently reproduce the frozen GP/RF pair and verify the actual40-series profile. This is preparation for the website work, not a claim those team checks are complete.
