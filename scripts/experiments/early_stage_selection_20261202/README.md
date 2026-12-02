# Version-specific selection studies

This work separates three outcomes: ranking useful GT-review candidates,
learning from the admitted labels, and preserving previous perception quality.
An older perception version or a controlled population is a separately named
study. Neither permits changing observed values or replacing an unsuccessful
primary endpoint with a favorable secondary metric.

## Fixed studies

| Unit | Comparison | Common conditions within the comparison |
|---|---|---|
| Original v6 factorial | Uniform, GP whole-quality, RGB-balanced random, RGB-balanced GP;512/2,048 additional masks | Original v6 EMA; frozen GP28 and RGB27/K8;10k updates, batch8=4new/4original replay;26,001 original images available |
| Rare-condition stress | GP whole-quality versus uniform;128 masks, three paired replicates | Explicit400-frame90:10 Sunny/Foggy13h versus Storm/Rainy mixture; batch2,8k updates; existing simulator tags construct the population, not the ranking |
| Additional r3 objective probe | Pure whole-quality GP49 versus the previously fixed same-r3 uniform bank;2,560 masks | Same r3 parent and exact10k prefix of its30k learning-rate horizon; separate resource gate, one/optionally two optimizer seeds |
| Prior spatial finding | Previously trained GP-utility and uniform descendants of r3 | No new training; the old auxiliary near-road finding is checked on new poses, with a predeclared whole-image noninferiority limit |
| Opened moving-cohort transfer | All six fixed rare-mixture children plus original-v6 parent on the earlier2,160-frame moving/JPEG90 cohort | No new training/capture; same FP32batch2 within this retrospective comparison; all models/seeds/conditions, separate from new confirmation |
| Headroom/coverage pilot | Environment-relative GP headroom and frozen-feature coverage versus uniform;128 masks | One resource-gated exploratory pair; reference quantiles use original GP fitting labels; batch2/8k updates; no candidate GT in ranking |

The original-v6 factorial seals one policy/budget from Dev before opening new
confirmation outcomes, originally planning two more matched
replicates. After the512-mask Dev results and before any2,048-mask Dev or new
confirmation outcome, an explicit futility amendment required at least0.002
Dev advantage over every named control to advance to those repeats. A stop
retains all first-seed endpoints but forbids primary or weak-weather efficacy
claims, even if the later descriptive confirmation looks favorable. A balanced-GP winner also retains the balanced-random control.
Every first-seed endpoint and every planned repeat must be reported, including
negative results. The GP-ranked bank is fixed across replicates, while uniform
memberships and optimizer seeds vary together; these are paired replicates,
not an isolated optimizer-only variance estimate.

The new confirmation is432 native-PNG frames: three fixed parked poses, six
weather settings,24hours, one first technically accepted frame per cell. It is
not a moving-route, independent-city, human-visibility or safety evaluation.
It is separate from the earlier2,160-frame JPEG90 cohort. The primary/spatial/rare/r3/headroom
questions share the432-frame grid; they are not independent replications of
each other. Hour/seed resampling intervals are conditional on the fixed sites,
with limited seeds and no familywise adjustment for the secondary studies.

The original-v6 GP setup already used2,480 fitting,612 calibration and937
Dev labels. Additional-mask budgets exclude that setup and the26,001 original
perception images. They do not establish net annotation-time savings. The
9,402-frame candidate pool explicitly reopens earlier controlled captures;
pool-uniform is not natural-driving prevalence. The original26,001 images
contain front/left/right views of8,667 moments.

## Reproduce admissions with external study assets

`prepare_admissions.py` accepts version-bound, GT-free RGB scores. It verifies
one NN identity, one quality model and ROI profile, and source-byte/pixel
identity before sealing four nested admission orders. A later explicit GT join
requires all selected RGB/Semantic filenames to exist under `--data-root`.
Semantic arrays are not opened by the selector; the downstream cache validates
their contents and target policy before training. Existing outputs are never
overwritten.

```bash
PYTHONPATH=src python scripts/experiments/early_stage_selection_20261202/prepare_admissions.py \
  --predictions "$RGB_PREDICTIONS" --source-manifest "$CANDIDATE_MANIFEST" \
  --budgets 512 2048 --selection-seed 201202 --output "$NEW_ADMISSION_DIR"
```

To join already available paired masks, use a new output directory and append
`--join-existing-GT --data-root "$DATA_ROOT"`. Explicit joining is an offline
step; runtime logging does not automatically approve data for training.

`diagnose_admissions.py` audits frozen banks using metadata histograms and
normalized GP-input distances. Simulator tags are descriptive, after selection.
A capture-condition count or feature distance is not independent semantic
scene diversity and does not explain retraining causality by itself.

The headroom helper in `quality_estimation.headroom_coverage` subtracts one
GP epistemic SD from the environment-relative predicted quality shortfall,
then greedily covers a fixed top4B shortlist in standardized GP-input space.
This is a combined heuristic, not exact posterior information gain, a
calibrated failure probability, or a human-visible failure threshold. It does
not alter the online policy.

Training uses the existing `quality_estimation.retrain_streaming` and
`evaluate_cached_perception` CLIs with external frozen manifests/protocols.
The optional `learning_rate_horizon_steps` field preserves an old schedule
when executing a shorter mathematical prefix; the default is unchanged.
Source commits, input hashes, recipes, time-only execution amendments and
actual completed endpoints belong to the evidence receipts and local asset
map. Current online model pointers require their own matched GP/Cal/native
acceptance and are not changed by these research comparisons.

`export_condition_tables.py` checks every completed432-frame model against its
registered primary macro and exports all heads/sites/conditions and original
retention endpoints. `plot_moving_transfer.py` separately checks the opened
2,160-frame diagnostic cohort, all seven models and all head/condition cells.
The historical confirmation manifest is preserved; a hashed derivative only
changes its role to opened diagnostic, keeping pixels/GT/cache/IDs unchanged.
Its role and supporting nature must not be described as a fresh test.
