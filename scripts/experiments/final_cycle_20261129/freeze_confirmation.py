"""Freeze version-bound models and the adoption hierarchy before new capture."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,subprocess
from common.bridge import sha256_file
from quality_estimation.perception_identity import identity_from_adaptation,baseline_identity
from quality_estimation.support_aware_review import SupportAwareReview


def read(path):return json.loads(Path(path).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['study','models-ready','parent-models-ready','gates','output']:
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();s=a.study;confirmation=s/'confirmation'
    if(a.output.exists()or list(confirmation.glob('*_before.json'))
       or list((confirmation/'runs').glob('*/manifest.jsonl'))
       or list((confirmation/'captures').rglob('*_Intensity.png'))):
        raise ValueError('confirmation freeze must precede every capture attempt')
    repo=Path(__file__).resolve().parents[3]
    if subprocess.check_output(['git','status','--porcelain','--','src','scripts','config','docker'],cwd=repo,text=True).strip():
        raise ValueError('commit execution source before the independent freeze')
    ready=read(a.models_ready);parent=read(a.parent_models_ready)
    choice=read(s/'protocol/perception_backend_choice.json')
    if choice['status']!='verified':raise ValueError('CUDA verification is incomplete')
    if ready['perception_identity']!=choice['selected']['perception_identity']:
        raise ValueError('ready models differ from the CUDA-checked endpoint')
    candidates=[]
    for label,report in [('selected',ready),('parent_r2',parent)]:
        if report.get('confirmation_accessed')is not False:raise ValueError('models already accessed confirmation')
        for path,digest in report['artifact_sha256'].items():
            if sha256_file(path)!=digest:raise ValueError('prepared artifact changed: '+path)
        if identity_from_adaptation(Path(report['perception_run']))!=report['perception_identity']:
            raise ValueError('perception lineage changed')
        for family,bundle_path in report['bundles'].items():
            if label=='parent_r2'and family!='primary':continue
            bundle=Path(bundle_path);model=SupportAwareReview(bundle,perception_identity=report['perception_identity'])
            name=family if label=='selected'else'parent_r2'
            pack=s/'confirmation'/('packs_selected'if label=='selected'else'packs_parent')/'confirmation.npz'
            if pack.exists():raise ValueError('independent model outputs already exist')
            candidates.append(dict(name=name,bundle=str(bundle),pack=str(pack),
                perception_identity=model.identity,bundle_manifest_sha256=sha256_file(bundle/'bundle_manifest.json')))
    protocol=s/'protocol/training_matched.json';training=read(protocol)
    retention_path=s/'protocol/review_retention_amendment_frozen.json'
    retention=read(retention_path)
    previous_bundle=Path(retention['reference_bundle'])
    if (retention['reference_name']!='previous_runtime'
            or not retention['reference_is_diagnostic_only']
            or sha256_file(previous_bundle/'bundle_manifest.json')!=retention['reference_bundle_manifest_sha256']):
        raise ValueError('previous runtime reference changed')
    previous=SupportAwareReview(previous_bundle,perception_identity=parent['perception_identity'])
    candidates.append(dict(name='previous_runtime',bundle=str(previous_bundle),
        pack=str(s/'confirmation/packs_parent/confirmation.npz'),
        perception_identity=previous.identity,bundle_manifest_sha256=retention['reference_bundle_manifest_sha256'],
        diagnostic_only=True,operational_encoding_shift=True))
    baseline=s/'protocol/original_v6_checkpoint.pt';baseline_id=baseline_identity()
    if sha256_file(baseline)!=baseline_id['checkpoint_sha256']:raise ValueError('original v6 comparison bytes differ')
    neural={'baseline_v6':dict(checkpoint=str(baseline),perception_identity=baseline_id,diagnostic_only=True),
        'parent_r2':dict(run=parent['perception_run'],perception_identity=parent['perception_identity'])}
    for arm in training['selection_arms']:
        run=s/'runs'/(arm+'_s291129');metadata=read(run/'run.json')
        if(metadata['steps']!=training['steps']or metadata['new_rows']!=3072 or metadata['replay_rows']!=31121
           or metadata['protocol_sha256']!=sha256_file(protocol)
           or metadata['parent_perception_identity']!=parent['perception_identity']):
            raise ValueError('unmatched neural control: '+arm)
        neural[arm]=dict(run=str(run),perception_identity=identity_from_adaptation(run))
    neural['selected']=dict(run=ready['perception_run'],perception_identity=ready['perception_identity'])
    plan=read(confirmation/'plan_frozen.json')
    document=dict(version='final-cycle-confirmation-freeze-1',frozen_utc=datetime.now(timezone.utc).isoformat(),
        confirmation_not_collected_at_freeze=True,source_git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
        source_sha256=sha256_file(Path(__file__)),models_ready_sha256=sha256_file(a.models_ready),
        parent_models_ready_sha256=sha256_file(a.parent_models_ready),
        cpu_choice_sha256=sha256_file(s/'protocol/perception_development_choice.json'),
        cuda_choice_sha256=sha256_file(s/'protocol/perception_backend_choice.json'),
        study_design_sha256=sha256_file(s/'protocol/adoption_and_training_design.json'),
        gates=read(a.gates),gates_sha256=sha256_file(a.gates),
        confirmation_plan_sha256=sha256_file(confirmation/'plan_frozen.json'),
        quality_reservation_sha256=sha256_file(s/'protocol/quality_fit_reservation_frozen.json'),
        camera_encoding_amendment_sha256=sha256_file(s/'protocol/camera_encoding_amendment_frozen.json'),
        original_v6_comparison_amendment_sha256=sha256_file(s/'protocol/v6_baseline_comparison_amendment_frozen.json'),
        environment_choice_sha256=sha256_file(s/'reports/environment_choice_ready.json'),
        prior_runtime_retention=retention,prior_runtime_retention_sha256=sha256_file(retention_path),
        recording_policies={name:dict(path=report['recording_policy'],sha256=sha256_file(report['recording_policy']))for name,report in [('primary',ready),('parent_r2',parent)]},
        marked_confirmation_sites=[r['route_id']for r in plan['routes']if r['expected_support_stratum']=='marked'],
        review_candidates=candidates,perception_models=neural,
        primary_review_name='primary',parent_review_name='parent_r2',
        window=100,fraction=.1,seed_per_window=281128,
        adoption_hierarchy=[
            'Only the Dev/CUDA-selected neural child can be promoted; RF/GP/random raw endpoints remain fixed diagnostic controls.',
            'Promote that child only if the independent neural gates pass; otherwise retain r2.',
            'On the accepted neural identity, adopt only its already frozen primary review policy if its own review/quality gates pass.',
            'If a neural-only improvement lacks an accepted review head, keep the identity-matched r2 online runtime until its replacement is validated.',
            'Family controls cannot replace the primary after opening confirmation. No automatic training admission.'],
        scope='Prospective same-map confirmation, whole-frame IoU target and offline image-band error labels. No new-city or physical-safety assertion.')
    a.output.write_text(json.dumps(document,indent=2,allow_nan=False)+'\n')
    print('FINAL CONFIRMATION FROZEN',document['source_git'],len(candidates),flush=True)


if __name__=='__main__':main()
