# Visibility-aware review: follow-up study

**No new conditional failure policy was adopted.** The deployed r3 perception checkpoint,49-feature quality GP,69-feature review GP and event operating point remain unchanged. This study separates whole-image overlap, engineering review targets and physical observability.

MORAI26R1 Capture Mode provided RGB and Semantic GT under six weather presets and05:00/07:00/13:00/21:00. The final prospectively frozen cohort contains480 uniformly sampled images from96 conditions at four stop-line approaches. Measured positions passed separation checks against all known quality roles and earlier collection routes. This is same-map quality-location separation, not independence from perception-training geography.

At the same48-image budget, the existing GP and both component-GP candidates recovered25 of28 proxy-positive images. Estimated-IoU ranking recovered24. The common-reference and e-means-reference candidates selected the same IDs as the existing GP. Only three near-FP images were available, below the registered minimum20. No new model or threshold was promoted.

Whole-image IoU below0.7 occurred in42 of212 night images without the defined near/upper review targets. These are engineering target negatives, not human-certified normal scenes. FN labels used RGB/GT contrast seeds extended within16-row GT components; FP labels retained all GT. The raw GT and raw IoU were preserved, and no NN retraining occurred.

A difficult night illustration remains ambiguous: retained-GT recall changed from0.7759 to0.8121 when matching tolerance changed from one to two pixels. All550 unmatched retained pixels at radius1 had intensity below0.05. This observation does not establish physical invisibility or justify removing dark GT automatically. Human visibility annotation and exposure/alignment QA remain necessary.

The RGB photometric-pca8/e-means K16 representation produced weather AMI0.586 and lighting AMI0.476, not classification accuracy. Two snowy night contexts had26/40 and1/40 proxy-positive images. The first had only21 Cal-normal images and fell back to the common reference. This helps identify coverage gaps; conditional selection benefit was not demonstrated. These cluster IDs differ from the deployed photo12 representation.

A separate18-setting opened-development control also tested Cal-normal predicted-IoU references by common, RGB-cluster and appearance groups. None passed both development populations; the prospective cohorts were not used to tune those references.

All480 original RGB images reproduced the frozen queue decisions without GT or simulator weather/time inputs. A matched CPU histogram backend resolved an observed NumPy-version discrepancy. The new CPU image preserves the separate40/50 GPU profiles; actual40-series hardware is still a teammate validation task.

A separate native ROS functional test used the unchanged operating point and the G recording volume. It scored336 frames at1.990Hz, with receiver-to-result P95 latency0.230s and zero idle original-image files. One continuous review request produced four archive segments:938 JPEG files,820 unique source frames. Four retained anchors replayed exactly. This proves recording/recovery functionality, not conditional-policy accuracy or human-wheel validation.

The first candidate's rejected confirmation and a second capture's geographic-scope correction are retained. The latter is a fresh diagnostic rather than a fully separated confirmation. Neither has been rewritten into a successful result. See [results and figures](START_HERE.md), [structured evidence](evidence.json) and [the operating decision](operating_decision.json).
