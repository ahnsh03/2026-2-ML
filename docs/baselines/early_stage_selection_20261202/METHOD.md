# Methods and execution boundaries

## Version and targets

The initial-stage parent is the original TwinLiteNet+ **Medium v6 EMA**. Its frozen GP28 predicts whole-image white+yellow lane IoU and near/far recall as three continuous targets with learned, nonzero task covariance. GP-quality admission ranks `1 − predicted whole-image IoU`; the rare-condition result does not establish a benefit from uncertainty acquisition.

The accepted r4 system has separate quality49/error69 inputs, zero task correlation in its separate targets, and its own GP/calibration. Both systems use the same fixed nine-region front-camera geometry. Frozen RGB27/e-means K8 groups are appearance groups, not verified weather classes. The deployment pointer remains unchanged.

## Executed comparisons

| Study | Added masks | Pairing | New/replay batch | Actual steps | Actual draws per new run |
|---|---:|---|---|---:|---|
| Original-v6 factorial | 512 / 2,048 | Four policies, one initial seed each; no further efficacy replicates after Dev futility | 4 / 4 | 10,000 | 40,000 new + 40,000 original replay |
| Rare-condition controlled study | 128 | Three paired optimizer seeds; GP membership fixed, uniform membership varies | 1 / 1 | 8,000 | 8,000 new + 8,000 original replay |
| Headroom/coverage pilot | 128 | One paired seed | 1 / 1 | 8,000 | 8,000 new + 8,000 original replay |
| Same-r3 quality-objective probe | 2,560 | One or two seeds, per the sealed Dev/time rule | 4 / 4 | 10,000 | 40,000 new + 40,000 cumulative replay |
| Spatial and moving-cohort checks | No new training | Previously fixed NN checkpoints | Inference only | 0 | 0 |

The original-v6 comparisons all make the exact original **26,001-image train split** available for replay: 8,667 synchronized moments × three camera views. Available membership, unique draws, repeated draws, and full epochs differ. Original validation has 1,404 images and no train/validation ID or decoded-pixel overlap. Exact original simulator clock metadata was not recovered for every historical sample; filenames are not promoted to verified clock ground truth.

The same-r3 probe uses its matched cumulative replay of **34,193 images**: 26,001 original plus 8,192 previously admitted images. This is distinct from the original-v6 replay pool.

Training uses BF16 forward with FP32 loss reductions, frozen BN running moments and teacher distillation; strict GPU bitwise determinism is not asserted. Every new run's scalar protocol, parent/checkpoint hash, steps, draws and hardware is retained in [executed recipes](reports/executed_training_recipes.json) and [training receipts](reports/training_receipts.json). All compared arms within each study share its recipe. Cross-study batch size, update count and replay proportion differ.

The same-r3 probe runs the exact first 10k sampler/LR steps of the old 30k schedule through the optional `learning_rate_horizon_steps` field. The reused uniform control is its old 10k snapshot from a 30k source execution. Mathematical prefix equivalence is verified; equal total source-execution/wall-clock cost is not claimed. The extra-seed decision uses only Dev gain and the sealed time reserve, before opening that probe's new outcomes.

The older GP-utility NN admission bank used near/far/off-road error weights 1 / 0.25 / 0.5 and priority-only admission; it excluded optional random-audit slots of the runtime review policy. The historical r1 2,048-mask bank instead used RF74 error-risk ranking plus 10% random audit, with a companion GP74 quality model. Neither bank should be relabelled as GP uncertainty acquisition.

## Admission and outcome separation

The 9,402-candidate pool explicitly reopens older controlled captures. RGB-only decisions are sealed before joining available paired masks; no candidate GT is read by the ranker. Pool-uniform selection is not natural-driving prevalence. Setup costs already include 2,480 GP-fit, 612 calibration and 937 Dev labels, in addition to original perception training. The added-mask budgets exclude those costs and do not establish net annotation-time savings.

The controlled rare study explicitly constructs 400 candidates: 360 Sunny/Foggy frames at 13h and 40 Storm/Rainy frames. Simulator metadata constructs the population but is absent from GP ranking. This is an artificial 90:10 composition, not an estimate of weather prevalence. It has no environment-balanced random arm at the same 128-mask budget, so it does not isolate GP-specific benefit from environmental reweighting. The four-policy factorial uses different budgets and optimization settings.

The original primary design planned three paired replicates. After all four 512-mask Dev results, **before any 2,048-mask Dev or fresh outcome**, an explicit amendment required the unchanged original choice to exceed every named control by at least 0.002 Dev IoU to proceed. Otherwise, all first-seed results are retained as descriptive endpoints, and primary/weak-weather efficacy is disabled even if fresh outcomes favor GP. This amendment was not part of the initial plan. The exact original source, technical failures and amendment hashes are preserved in [protocol and execution](reports/protocol_and_execution.json).

## New 432-frame assessment

The grid is three **parked poses** × six weather settings × 24 simulator hours × one first technically accepted frame per cell. New raw capture is 1280×720 native PNG. The fixed model transform letterboxes to 640×384, with the valid 640×360 area used for masks and displays. Original BGRA capture is read using the established alpha-dropping path. RGB uniqueness and fixed-pose GT stability have separate technical receipts.

Whole-image lane IoU combines white+yellow. Drivable, white, yellow and stopline heads are also retained. A minimum of 50 GT pixels defines support; empty/unsupported class cases remain explicit. Weather/hour cells receive equal weight and supported sites equal weight inside a cell. The primary lane has support in every declared cell. CSV exports verify site/cell/primary aggregate equality against the scientific reports.

Legacy retention tables preserve the original summary's mean over defined frames and pooled-pixel IoU. A separately recomputed `supported_rows_GT50` column counts frames meeting the 50-pixel criterion; it does not retroactively change the summary mean's denominator.

Public per-route retention dictionaries use sorted `legacy_group_XX` aliases in place of original capture names. All numerical values are unchanged, exact nested equality outside those labels was checked, and raw report hashes remain in the source receipts. The original reports and name mapping stay in the external ledger.

The new poses exclude declared candidate/Dev/previous-confirmation routes. Registered training, Dev and legacy ID/pixel overlaps are zero. This does not guarantee independence from every original pretraining or GP-fit location. Three poses on one map are not three cities or a moving-route stress test. The same 432-frame grid is shared across questions; these are not multiple independent replications. Conditional hour/paired-replicate intervals have limited seeds and fixed sites. Secondary studies have no familywise multiplicity correction.

## Opened moving-cohort transfer

All six already fixed rare-mixture children plus the original parent are also evaluated on the earlier **2,160-frame** six-weather × 24-hour × three short moving segments × five-frame cohort. The analysis was fixed before new 432-frame model outcomes, but this older cohort had already been opened. Its role-only diagnostic derivative preserves original RGB/GT/cache/IDs and the original manifest. No new training, raw-data duplication or driving capture is used.

Every model within this transfer comparison uses FP32 batch2 and the historical native-resolution JPEG90 roundtrip. This differs from native-PNG assessment and the earlier r4 report's FP32 batch4. Its results remain separate and cannot replace an unsuccessful new primary or be called an untouched independent test.

## Retention, interpretation and publication

Original-v6 retention limits are lane −0.005, drivable −0.003 and white/yellow/stopline −0.01 IoU relative to the parent on original validation. Passing permits a bounded decline; it does not mean zero loss. In the positive rare study, stopline is close to the allowed decline. Use all heads and all seeds with the headline.

The headroom pilot uses original GP-fit groupwise 90th IoU quantiles, a one-epistemic-SD penalty, and standardized GP28 feature coverage in a fixed top-4B shortlist. It is a combined heuristic, without component ablations, exact posterior-information-gain derivation or human-visibility calibration. Feature distance and nominal clock-bin composition are descriptive, not semantic diversity or causal failure labels.

Semantic GT measures simulator masks, not human-visible lane extent or safety. Keep undefined normal-scene FPR, negative trials, version boundaries and setup-label costs in public explanations. Report quality estimation, review retrieval and downstream learning as distinct outcomes. New research artifacts do not change r4 deployment or the website.
