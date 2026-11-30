# Compact appearance groups and whole-image IoU references

This experiment keeps the nine-region camera geometry and perception checkpoint
fixed. It fits 3–5 RGB appearance groups offline and uses the exact same frozen
normalization, centers and named inputs for online assignment. Groups describe
appearance; they do not assert a simulator clock hour or weather class.

The tools separate fitting, calibration, opened development comparison and a
new, prospectively frozen confirmation. Raw white/yellow IoU is unchanged.
GT-supported near/offroad targets are offline engineering proxies. RGB, frozen
perception outputs and already computed features are the online inputs.

| Tool | Purpose |
|---|---|
| `prepare_rgb_fitting.py` | Combine explicitly fitting-role RGB without GT arrays |
| `combine_fitting_sources.py` | Preserve source roles while constructing a bounded GP fitting pool |
| `filter_fitting_population.py` | Compare a predeclared capture-batch fitting population |
| `fit_compact_environment.py` | Fit e-means with 4/6/8 appearance descriptors and K3/4/5 |
| `fit_quality_refresh.py` | Compare same-column GP recipes using fitting folds only |
| `compare_iou_policies.py` | Fit references on Cal; compare on opened Dev |
| `build_iou_bundle.py` | Bind a chosen reference to one exact GP/perception/appearance version |
| `prepare_environment_arrays.py` | Freeze RGB reference arrays without another feature extraction |
| `plan_confirmation.py` | Select map locations by geometry without inspecting outcomes |
| `freeze_compact_policy.py` | Verify and freeze models, source and complete location references |
| `assess_confirmation.py` | Evaluate once on new frozen captures; preserve negative results |
| `render_evidence.py` | Render descriptive figures and a path-free public summary |

Faiss is needed for fitting only. Runtime assignment uses NumPy and the small
frozen center array. The scientific baseline is
[e-means](https://arxiv.org/abs/2611.09501), with the
[official implementation](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means).
The paper's large embedding speedups are not a claim about this small RGB study.

Run each tool with `--help` and `PYTHONPATH=src:.`. Inputs and outputs are explicit
local paths; the tools do not activate a runtime. Cal/Dev labels cannot enter
fitting, and the final confirmation cannot be used to adjust a selected cutoff.
