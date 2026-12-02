# Project-page and English presentation handoff

Keep the deployed r4/GP49/69 system separate from these older-model studies. The strongest current-version result remains condition-balanced lane IoU **0.73514 → 0.75233**, using uniform admission, on the earlier 2,160-frame moving/JPEG90 cohort. Current GP MAE **0.04133** and weighted review recall **20.72% vs 10.04% random** at a 10% budget measure quality estimation and retrieval. They do not establish GP-caused downstream improvement.

## Controlled positive result

“In a disclosed rare-condition candidate mixture, GP quality ranking improved downstream lane IoU over equal-budget uniform admission.”

Original-v6 parent; 400 candidates with an artificial 90:10 Sunny/Foggy-at-13h versus Storm/Rainy mixture; 128 added masks; three paired replicates. GP ranking uses predicted whole-image IoU, not candidate GT or simulator tags. Storm/Rainy gain: **+4.777 pp**, conditional 95% interval **[+2.577, +8.148] pp**. Whole six-weather × 24-hour grid gain: **+3.254 pp**. Preset target/global/retention gates: **True**.

Use [figure 05](figures/05_rare_condition_stress.png). This is a restricted older-model study, not latest-r4 superiority or natural weather prevalence. Its 128-mask design has no environment-balanced random control, so it does not isolate a uniquely GP-specific advantage over environmental reweighting. Stopline IoU fell by about 0.92 pp within the preset 1 pp tolerance. GP setup labels are excluded from the added-mask budget. No total annotation-time saving is established.

## Opened moving-cohort transfer

All six fixed rare-mixture children and the original parent were additionally evaluated on the previously opened 2,160-frame moving/JPEG90 cohort, with FP32 batch2 throughout. Target Storm/Rainy gain: **+4.124 pp**; whole-grid gain: **+3.105 pp**; supportive gates: **True**. Use [figure 10](figures/10_opened_moving_transfer.png). This is retrospective support, not a fresh untouched test. No new driving video was captured for this study.

## Retain the negative and mixed results

The broad original-v6 factorial retained all four policies at both 512 and 2,048 masks. Uniform admission remained stronger. A disclosed Dev-only futility amendment stopped further replicates before 2,048-mask Dev and fresh outcomes were opened; single-seed descriptive endpoints do not support an efficacy claim. See figures 01–03 and the full tables.

The earlier-r1 positive lane result was **RF74 error-risk curation**, not GP-only ranking: mean +0.493 pp across three fixed-bank optimizer seeds, near FN −10 frames, near FP +0.33 frames. Stopline/FP gates failed and the original adoption verdict remains “maintain.” Use figure 11 only with that tradeoff.

Additional same-r3 whole-quality objective probe: **+0.186 pp**, **1 seed(s)**. It uses an exact 10k mathematical prefix of the older 30k schedule, not equal total source-execution cost. Figure 06 is exploratory.

New spatial confirmation: near F1 **+0.145 pp**, near errors **90→86/432**, but preset minimum-effect gates failed. Figure 07 cannot replace the unsuccessful whole-IoU comparison.

One-pair headroom/uncertainty/coverage pilot: whole IoU **-3.016 pp**; retention pass **False**. Figure 08 is a combined heuristic, without component ablations or a calibrated human-visibility target.

## Cases, captions and talk structure

[CASE_GUIDE](CASE_GUIDE.md) maps each image to its actual budget, seed and NN pair. Use `rare_case_contacts/` for the positive 128-mask example; `case_contacts/` shows the separate 2,048-mask factorial. All 12 fixed day/night cases are retained in each regime, including small gains and regressions. An individual case is not the three-replicate aggregate.

Suggested 8-minute allocation: problem 45 s; ROI/features/GP 75 s; quality estimation and budgeted retrieval 75 s; event-only ROS system 60 s; controlled downstream comparison 110 s; mixed results/limitations 55 s; conclusion 60 s. Introduce the task without relying on previous course presentations.

The new accuracy grid contains 432 native-PNG frames from three parked poses, six weather settings and 24 hours. It is not a moving-route or independent-city test. The existing r4 60-second monitor clip belongs to the prior release evidence. Keep those cohorts and model versions in their captions. The same grid supports several analyses; their intervals are conditional and secondary comparisons have no familywise correction. Website source and publication were not changed.
