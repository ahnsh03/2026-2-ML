# GP default: prospective offline confirmation

Neural promotion: **True**. Accepted GP pair: **selected_GP**.

## Version-matched neural results

| Endpoint | Supported road-macro lane IoU | Near supported-error rate |
|---|---:|---:|
| parent | 0.687249 | 0.552083 |
| selected | 0.741753 | 0.284722 |

Lane IoU gain: **0.054504**; paired weather/hour-block 95% interval [0.047639, 0.061267].
Primary evaluation uses the frozen JPEG90 approximation. Raw PNG is a separate secondary result.

## Whole-image quality and 10% review

| Candidate | Q / error columns | Supported-road MAE | 90% coverage | Weighted error recall | Random mean |
|---|---|---:|---:|---:|---:|
| selected_GP | 49 / 69 | 0.039149 | 0.980903 | 0.184466 | 0.101553 |
| selected_RF | 49 / 64 | 0.048040 | 0.963542 | 0.194175 | 0.101553 |
| parent_GP | 49 / 69 | 0.046610 | 0.982639 | 0.146104 | 0.100649 |

RF is a diagnostic control; it cannot replace the GP default after this confirmation.
The aggregate JSON preserves error populations, the non-deployable GT oracle bound, raw secondary results, matched GP/random neural comparisons and failed gates. A failed outcome remains a failed outcome.

## GT exploration: opened-development diagnostic

Baseline road-macro MAE: 0.052082. There are 12 requested labels per held-road fold.

| Selection | Updated road-macro MAE | Mean usable quality labels |
|---|---:|---:|
| pointwise_variance | 0.052096 | 4.67 |
| conditional_information | 0.052016 | 6.00 |
| supported_conditional_information | 0.051972 | 6.00 |
| random_mean | 0.051896 | 8.34 |

Conditional GP information is an optional model-implied exploration criterion. Its value must be measured after GT acquisition; this small diagnostic does not establish superiority over random. Labels without sufficient whole-image lane support cannot condition the quality GP. This is not a new independent test, a neural retraining experiment, or an online GT update.

## Limits

- Same-map prospective roads, not a new city.
- One optimizer seed and one selection draw per neural arm.
- IoU/MAE use the 0–1 scale. Uncertainty is not a failure probability.
- Windowed 10% review recall is distinct from live clip recording rate.
- Native ROS and physical wheel/hardware evidence are reported separately.

## Provenance

[Aggregate metrics and original source hashes](aggregate_evidence.json). Row memberships and private paths were omitted; the public file hash is distinct from the original source hashes.
