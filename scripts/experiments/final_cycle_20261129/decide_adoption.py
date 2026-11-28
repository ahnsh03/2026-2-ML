"""Apply the frozen hierarchy; never replace a primary with a test-winning arm."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json
from common.bridge import sha256_file


def choose(freeze,neural,review):
    results=review['results'];primary=freeze['primary_review_name'];parent=freeze['parent_review_name']
    neural_accepted=neural['selected_is_existing_parent']or neural['new_child_passes']
    selected_name=primary if neural_accepted else parent
    def accepted(name):return results[name]['review_gate']['passes']and results[name]['quality_gate']['passes']
    # Only the already declared primary/parent hierarchy can be used. Even an
    # excellent RF_only/GP_only or random neural control is not a replacement.
    if accepted(selected_name):online_name=selected_name
    elif selected_name==primary and accepted(parent):online_name=parent
    else:online_name=None
    selected=next(v for v in freeze['review_candidates']if v['name']==online_name)if online_name else None
    return dict(neural_development_promotion=bool(neural['new_child_passes']),
        accepted_perception_identity=freeze['perception_models']['selected'if neural_accepted else'parent_r2']['perception_identity'],
        online_review_name=online_name,new_online_pipeline_accepted=online_name is not None,
        online_perception_identity=selected['perception_identity']if selected else freeze['perception_models']['parent_r2']['perception_identity'],
        online_bundle=selected['bundle']if selected else None,
        online_bundle_manifest_sha256=selected['bundle_manifest_sha256']if selected else None,
        recording_policy=freeze['recording_policies'][online_name]if online_name else None,
        quality_kind=results[online_name]['quality_kind']if online_name else None,
        error_kind=results[online_name]['error_kind']if online_name else None,
        fallback='none'if online_name==primary else'frozen_parent_refit'if online_name==parent else'previously_confirmed_r2_runtime_only',
        neural_failed_gates=neural['failed_gates'],
        review_gates={name:dict(review=results[name]['review_gate'],quality=results[name]['quality_gate'])for name in [primary,parent]},
        controls_cannot_replace_primary=True,automatic_training_admission=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['freeze','neural','review','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve an existing adoption decision')
    read=lambda path:json.loads(path.read_text());freeze=read(a.freeze);neural=read(a.neural);review=read(a.review)
    if(neural['source_freeze_sha256']!=sha256_file(a.freeze)or review['confirmation_freeze_sha256']!=sha256_file(a.freeze)
       or not neural['no_post_confirmation_retuning']or not review['selection_before_GT']):
        raise ValueError('assessment does not belong to the frozen protocol')
    identities={value['name']:value['perception_identity']for value in freeze['review_candidates']}
    for name,result in review['results'].items():
        if identities[name]!=result['perception_identity']:raise ValueError('review identity changed')
    result=dict(version='final-cycle-adoption-decision-1',decided_utc=datetime.now(timezone.utc).isoformat(),
        **choose(freeze,neural,review),source_freeze_sha256=sha256_file(a.freeze),
        source_neural_report_sha256=sha256_file(a.neural),source_review_report_sha256=sha256_file(a.review),
        source_sha256=sha256_file(Path(__file__)),
        scope='Offline adoption decision only. Publishing artifacts and actual ROS integration need their own verification. Rejected family controls are never substituted after confirmation.')
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('OFFLINE DECISION',result['fallback'],result['quality_kind'],result['error_kind'],flush=True)


if __name__=='__main__':main()
