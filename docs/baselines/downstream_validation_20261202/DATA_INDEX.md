# Completed offline evidence — data index

`current_*` is the frozen r3 reference; `selected_*` is the r4 child. These are experiment role names, not the current deployment pointer. Native activation is recorded separately in `reports/native_validation.json`.

NN Dev choice: **UniformRandom** at common **10,000** optimizer steps. NN confirmation passes: **True**. Online adoption needs a separate matched-GP/native decision.

Full confirmation: **2160frames =6weather×24hours×3short segments×5frames**. Primary IoU gives equal weight to weather/hour cells and supported sites. One seed and one map; original pretraining/GP geography is not fully independent.

| Arm | Equal-condition lane IoU | Change vsr3 (IoU points) | NN guards |
|---|---:|---:|---|
| LegacyGP | 0.75064 | +1.550 | pass |
| ClusterIoU | 0.74978 | +1.464 | pass |
| RGBBalancedRisk | 0.74887 | +1.373 | pass |
| UniformRandom | 0.75233 | +1.719 | pass |
| ReplayOnlyCumulative | 0.74220 | +0.706 | pass |
| CommonIoU | 0.75035 | +1.521 | pass |
| RGBBalancedRandom | 0.75125 | +1.611 | pass |

r3parent equal-condition IoU: **0.73514**. Guards passing for an unselected control does not promote it after the test.

| Version/family | Quality condition-macro MAE | Quality/error columns | Weighted error recall | Matched random |
|---|---:|---:|---:|---:|
| current_GP | 0.04428 | 49/69 | 21.14% | 10.00% |
| current_RF | 0.04073 | 49/64 | 21.09% | 10.00% |
| selected_GP | 0.04133 | 49/69 | 20.72% | 10.04% |
| selected_RF | 0.04253 | 49/49 | 19.68% | 10.04% |

Recall uses a fixed windowed10% review budget; it is neither precision nor live recording fraction. GP/RF target populations can differ between NNversions; compare families within a version.

Figures00–12,complete condition/head/site CSVs,original assessment hashes,and12fixed SiteA display cases are included. Original576-frame claims and the existingr3 demo remain separately versioned historical evidence.

This export is the evidence handoff. Final publication and runtime status are recorded separately after review; no site implementation or deployment was performed.
