"""Render hash-matched results without fixed population counts or success claims."""
from pathlib import Path
import argparse,json,math
from common.bridge import sha256_file


def number(value,digits=4):return 'undefined'if value is None else f'{value:.{digits}f}'
def read(path):return json.loads(Path(path).read_text())


def validate_online(freeze,decision,live):
    for key in ['actual_gpu_test','actual_simulator','observer_emits_vehicle_commands','physical_wheel_input_test']:
        if type(live.get(key))is not bool:raise ValueError('online evidence requires an explicit boolean: '+key)
    if live['observer_emits_vehicle_commands']:raise ValueError('RGB observer cannot claim vehicle actuation')
    for key in ['received_messages','scored_frames','clips']:
        if type(live.get(key))is not int or live[key]<0:raise ValueError('invalid online population: '+key)
    if live['scored_frames']>live['received_messages']:raise ValueError('more scored frames than received messages')
    if decision['new_online_pipeline_accepted']:
        identity=decision['online_perception_identity'];bundle=decision['online_bundle_manifest_sha256']
    else:
        prior=next((v for v in freeze['review_candidates']if v['name']=='previous_runtime'),None)
        if prior is None:raise ValueError('retained runtime has no frozen reference identity')
        identity=prior['perception_identity'];bundle=prior['bundle_manifest_sha256']
    if live.get('perception_identity')!=identity or live.get('bundle_manifest_sha256')!=bundle:
        raise ValueError('live evidence uses a different accepted or retained runtime')


def validate(freeze_path,neural_path,review_path,decision_path):
    freeze,neural,review,decision=map(read,[freeze_path,neural_path,review_path,decision_path])
    def finite(value):
        if isinstance(value,float) and not math.isfinite(value):
            raise ValueError('nonfinite report metric')
        if isinstance(value,dict):
            for part in value.values():finite(part)
        elif isinstance(value,list):
            for part in value:finite(part)
    for document in [freeze,neural,review,decision]:finite(document)
    digest=sha256_file(freeze_path)
    if(neural['source_freeze_sha256']!=digest or review['confirmation_freeze_sha256']!=digest
       or decision['source_freeze_sha256']!=digest
       or decision['source_neural_report_sha256']!=sha256_file(neural_path)
       or decision['source_review_report_sha256']!=sha256_file(review_path)):
        raise ValueError('reports describe different frozen runs')
    if set(neural['scores'])!=set(freeze['perception_models']):raise ValueError('neural controls missing')
    expected={v['name']:v['perception_identity']for v in freeze['review_candidates']}
    if set(expected)!=set(review['results']):raise ValueError('review controls missing')
    for name,result in review['results'].items():
        if result['perception_identity']!=expected[name]:raise ValueError('report perception identity differs')
        if result['quality']['rows']<result['quality']['defined_rows']:raise ValueError('quality population count differs')
        near=result['review']['near_review']
        if near['selected_events']>min(near['event_rows'],near['selected_rows']):raise ValueError('impossible review count')
    try:from .decide_adoption import choose
    except ImportError:from decide_adoption import choose
    if any(decision.get(key)!=value for key,value in choose(freeze,neural,review).items()):
        raise ValueError('report decision differs from the assessment gates')
    return freeze,neural,review,decision


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['freeze','neural','review','decision','output']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--online',type=Path);a=p.parse_args()
    if a.output.exists():raise ValueError('preserve the previous report; choose a new output')
    freeze,neural,review,decision=validate(a.freeze,a.neural,a.review,a.decision)
    primary=review['results'][freeze['primary_review_name']]
    lines=['# Final environment sweep and online review','',
        'This report is generated from matched frozen artifacts. IoU and MAE use the 0–1 scale; an MAE of 0.03 means an average absolute error of 3 IoU percentage points.','',
        '## Decision','',
        f"- Neural development promotion: **{decision['neural_development_promotion']}**.",
        f"- Accepted new online pipeline: **{decision['new_online_pipeline_accepted']}**; hierarchy: `{decision['fallback']}`.",
        f"- Online review candidate: `{decision['online_review_name']}`. Family controls cannot replace the preselected primary after confirmation.",
        '- Offline supported errors and review requests are not physical safety/visibility labels. Training admission remains a separate reviewed operation.','',
        '## Paired perception update','',
        '| Fixed endpoint | Marked-link macro IoU | Near supported-error rate |',
        '|---|---:|---:|']
    for name,result in neural['scores'].items():
        lines.append(f"| {name} | {number(result['marked_macro'])} | {number(result['image_band_errors']['near']['supported_error_frame_rate'])} |")
    interval=neural['paired_condition_bootstrap']['gain95_interval']
    lines+=['',f"The preselected endpoint changed marked-link macro IoU by **{number(neural['marked_macro_gain'])}** versus r2. The paired condition-block 95% interval is [{number(interval[0])}, {number(interval[1])}].",
        'There is one optimizer seed per arm. The intervals are conditional on these fixed links; they are not new-city or repeated-training evidence. Neural evaluation uses canonical PNG inputs.','',
        '## Whole-frame quality and data review','',
        '| Frozen candidate | Q family / exported columns | Review family / exported columns | Supported-link MAE |90% interval coverage | Mean interval width |',
        '|---|---|---|---:|---:|---:|']
    for name,result in review['results'].items():
        lines.append(f"| {name} | {result['quality_kind']} / {result['quality_columns']} | {result['error_kind']} / {result['error_columns']} | {number(result['supported_quality_macro_mae'])} | {number(result['supported_interval90_macro_coverage'])} | {number(result.get('supported_interval90_macro_mean_width'))} |")
    lines+=['','Exported input widths are shown. Fresh compiled candidates remove constant/unused fitted inputs only with an exact function-equivalence check; the previous-runtime reference retains its historical interface. Original fitting widths remain in each model record. Empty IoU unions remain undefined.','',
        f"Review is evaluated in windows of {review['window']} frames with a {number(review['budget_fraction']*100,1)}% budget and the same partial-window rule as online. All RGB selections were frozen before GT was attached.",'',
        '| Candidate | Frames | Near events | Selected / found | Near recall | Window-only oracle bound | Utility recall | Random utility recall |',
        '|---|---:|---:|---|---:|---:|---:|---:|']
    for name,result in review['results'].items():
        near=result['review']['near_review']
        lines.append(f"| {name} | {near['population']} | {near['event_rows']} | {near['selected_rows']} / {near['selected_events']} | {number(near['recall'])} | {number(near.get('window_only_recall_upper_bound',near['recall_ceiling_at_budget']))} | {number(result['review']['utility_recall'])} | {number(result['random100_mean']['utility_recall'])} |")
    policy=primary['policy']
    lines+=['',f"The preselected primary policy is `{policy['mode']}` / `{policy['grouping']}`, beta={policy['beta']}, information fraction={policy['information_fraction']}.",
        'Model/policy comparisons and thresholds were selected on Dev/Cal before these results. A higher-scoring control is reported without being substituted. Quality fitting and review assessment approximate the native ROS JPEG90 domain; received JPEG is not recompressed online.','']
    if freeze.get('prior_runtime_retention'):
        lines+=['The previous deployed runtime is an additional frozen reference, evaluated on the same JPEG90 inputs. Replacement heads must also pass its prespecified quality/utility/near-recall retention guards. A native-trained historical head consuming JPEG is an operational shift diagnostic, not a newly trained candidate.','']
    lines+=['## RGB environment context','',
        '| Candidate | Weather classifier BA | SDK-hour lighting BA | Marking-presence BA | Cluster weather BA | OOD fraction |',
        '|---|---:|---:|---:|---:|---:|']
    for name,result in review['results'].items():
        context=result['environment'];c=context['classifier']
        lines.append(f"| {name} | {number(c['weather']['balanced_accuracy'])} | {number(c['lighting']['balanced_accuracy'])} | {number(c['presence']['balanced_accuracy'])} | {number(context['cluster_semantic']['weather']['balanced_accuracy'])} | {number(context['ood_fraction'])} |")
    lines+=['','RGB classifiers and fit-derived cluster maps are different from SDK metadata. Illumination bins describe measured brightness, not clock accuracy. ROI bands are not semantic sky/road segmentations.','',
        '## Live observer','']
    if a.online:
        live=read(a.online)
        validate_online(freeze,decision,live)
        lines+=[f"Actual CUDA test: **{live['actual_gpu_test']}**; actual simulator: **{live['actual_simulator']}**.",
            f"Received {live['received_messages']} messages; scored {live['scored_frames']} frames; saved {live['clips']} event clips.",
            f"Observer vehicle commands: **{live['observer_emits_vehicle_commands']}**. Manual physical-wheel input test: `{live['physical_wheel_input_test']}`."]
        identity=live.get('perception_identity')
        if identity:
            lines += [f"Live perception checkpoint SHA256: `{identity['checkpoint_sha256']}`; review bundle: `{live['bundle_manifest_sha256']}`.",
                'This operational test identifies the actual runtime pair. It does not create additional GT accuracy evidence.']
    else:lines+=['Live integration is pending. Offline adoption alone does not certify a working ROS connection or recording trigger.']
    lines+=['','## Limits','',
        '- Controlled weather/hour sweeps on new same-map segments, with correlated frames and limited road diversity.',
        '- Near/far are fixed image bands. Error labels use the frozen support/precision/recall definition; they do not establish physical visibility or safety.',
        '- A recording gate requests review. Ground-truth joining, deduplication and training admission are separate offline steps.',
        '- Actual RTX40 validation belongs to the teammate; this run does not claim that hardware test.','',
        '## Provenance','',f"Frozen source commit: `{freeze['source_git']}`. Frozen at `{freeze['frozen_utc']}`.",'']
    inputs=dict(freeze=a.freeze,neural=a.neural,review=a.review,decision=a.decision)
    if a.online:inputs['online']=a.online
    for key,path in inputs.items():lines.append(f"- {key} SHA256: `{sha256_file(path)}`")
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text('\n'.join(lines)+'\n')
    a.output.with_suffix('.receipt.json').write_text(json.dumps(dict(
        source_sha256=sha256_file(Path(__file__)),input_sha256={key:sha256_file(path)for key,path in inputs.items()},
        report_sha256=sha256_file(a.output),population=primary['quality']['rows'],
        new_online_pipeline_accepted=decision['new_online_pipeline_accepted'],live_report_supplied=a.online is not None),indent=2)+'\n')
    print('MATCHED REPORT',a.output,flush=True)


if __name__=='__main__':main()
