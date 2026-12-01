# Claims ledger

Use the scope in the same sentence or figure caption as the number. [Reports and tables](DATA_INDEX.md) preserve the numerical sources.

| Claim | Status and boundary | Evidence |
|---|---|---|
| A new perception update improved condition-balanced accuracy | Confirmed for the sealed UniformRandom10k candidate: r3.73514 → r4.75233; one seed, one map,2,160frames | [NN assessment](reports/perception_confirmation.json) |
| The gain is entirely extra optimization on old data | Not supported: same-budget replay-only.74220, below r4.75233. Old-image exposure and view mixture differ, so this is not a complete pure-new-data causal isolation | [Matched controls](tables/matched_results.csv) |
| Less night-biased curation gives a larger overall gain | Not established. Balanced random slightly exceeds legacy GP but not uniform random; balanced risk is lower | [Distribution/result plot](figures/06_budget_and_bias.svg) |
| GP selection always beats random retraining | Not established for the primary IoU. GP mining has fewer near-error frames; treat that as an auxiliary tradeoff | [Spatial audit](reports/spatial_tradeoff.json) |
| GP estimates r4 whole-frame IoU accurately on this cohort | MAE.04133; no claim about all unseen domains or error bounds on each frame | [GP/RF assessment](reports/review_confirmation.json) |
| GP selects more useful proxy-error samples than random | 20.72% weighted recall versus10.04% random at the same10% windowed budget. Different from precision and clip rate | [Review comparison](reports/review_comparison.json) |
| GP outperforms RF on every metric | No. r4 GP has slightly lower quality MAE and higher weighted recall; RF has slightly higher pooled near-error recall. E69/E49 inputs differ | [Same-NN comparison](reports/review_confirmation.json) |
| Predictive intervals are both calibrated and tight | Coverage97.41%, mean width.3890. Broad empirical intervals; no safety or sharpness guarantee | [Interval audit](reports/review_comparison.json) |
| Every weather/hour marginal improves | Yes for the six weather and24hour marginals of the chosen NN;8/144 weather-hour and74/432 site-condition cells still decline | [Full grid](tables/all_models_heads_sites_weather_hour.csv) |
| Every error type improves | No: near FN347→314, near FP83→84, upper/bonnet FP41→74 | [Component counts](reports/spatial_tradeoff.json) |
| Normal night false alarms were measured on this new cohort | No. Far binary flags are positive for every frame, so joint-normal count is0 and its false-request rate is undefined | [Target-support audit](reports/condition_table_receipt.json) |
| Cumulative v6→r4 improvement proves the GP selector caused it | No. Version history combines continued training and multiple data updates | [Version history](reports/version_history.json) |
| Native event-only logging works with the updated pair | Read the separately sealed native acceptance record; functional checks are distinct from accuracy and visibility | [Native acceptance](reports/native_validation.json) |
| The observer drives the vehicle | False. It observes native ROS RGB and emits no steering/throttle/brake commands. Stationary weather QA and historical research driving are labeled separately | [Method](METHOD.md) |
| GP uncertainty automatically declares failure | False. Default utility ranking is mean-only; optional conditional information plans GT acquisition without seeing GT | [Method](METHOD.md) |
| e-means clusters are certified weather/time labels | False. They are RGB appearance groups; simulator tags are offline references | [Method](METHOD.md) |
| BO, conditional thresholds or GP label exploration have proven added benefit | Not established; retain the negative findings and distinguish functional implementation from adoption | [Previous policy study](../compact_environment_20261201/START_HERE.md) |

Real-road transfer, human visibility labels, actual40-series hardware, and a person operating the wheel are separate checks. Raw data/optimizer/full membership ledgers remain outside Git; verified inference weights and selected display examples are shared.
