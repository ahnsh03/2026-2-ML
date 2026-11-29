"""Publish the new prospectively accepted GP pair and a checked parent fallback.

Historical RF-primary releases and their publication rules remain unchanged.
This is a new user-directed GP cycle with explicitly reopened Dev and new data.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import re
import shutil
import sys

repo=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(repo))
from common.bridge import sha256_file
from quality_estimation.event_runtime import event_runtime
from quality_estimation.perception_identity import load_adaptation
from quality_estimation.runtime_catalog import verify_repository_bundle
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.training_exposure import checkpoint_exposure
from scripts.experiments.gp_event_20261130.decide_adoption import validate,choose
from scripts.experiments.final_cycle_20261129.publish_runtime import copy_bundle,ensure_perception,save


def read(path):
    return json.loads(Path(path).read_text())


def old_runtime(catalog):
    bundles={'primary':dict(path=catalog['reference_review_bundle'],bundle_manifest_sha256=catalog['review_bundle_manifest_sha256'])}
    bundles.update({{'GP_only':'GP','RF_only':'RF'}.get(k,k):v for k,v in catalog.get('comparison_review_bundles',{}).items()})
    return dict(perception_release=catalog['perception_release'],review_bundles=bundles)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['repo','freeze','neural','review','decision','selected-ready','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--runtime-version',default='gp-event-20261130')
    p.add_argument('--perception-version',default='m-v6-r3-20261130')
    a=p.parse_args();root=a.repo.resolve()
    if root!=repo:raise ValueError('publish into the reviewed source repository')
    if a.output.exists():raise ValueError('preserve the publication receipt')
    if any(not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}',v)for v in [a.runtime_version,a.perception_version]):
        raise ValueError('simple version names required')
    freeze,neural,review=validate(a.freeze,a.neural,a.review)
    decision=read(a.decision);computed=choose(freeze,neural,review)
    if any(decision.get(k)!=v for k,v in computed.items()):raise ValueError('adoption decision differs from the frozen rules')
    for path,key in [(a.freeze,'source_freeze_sha256'),(a.neural,'source_neural_sha256'),(a.review,'source_review_sha256')]:
        if decision[key]!=sha256_file(path):raise ValueError('adoption source report changed')
    if sha256_file(a.selected_ready)!=freeze['selected_ready_sha256']:raise ValueError('selected refit changed after freeze')
    ready=read(a.selected_ready)
    catalog_path=root/'models/catalog.json';registry_path=root/'config/perception_releases.json'
    catalog,registry=read(catalog_path),read(registry_path)
    previous=old_runtime(catalog);history=list(catalog.get('historical_runtimes',[]))
    if previous not in history:history.append(previous)
    old_pointer_path=root/'models/online/current.json';old_pointer=read(old_pointer_path)
    archive=root/'models/online/history'/(old_pointer['runtime_version']+'.json')
    archive.parent.mkdir(parents=True,exist_ok=True)
    if archive.exists():
        if archive.read_bytes()!=old_pointer_path.read_bytes():raise ValueError('historical online pointer differs')
    else:shutil.copyfile(old_pointer_path,archive)
    development_release=None;development_version=registry['active_development_version']
    if decision['neural_development_release_accepted']:
        identity=freeze['perception_models']['selected']['perception_identity']
        development_version,development_release=ensure_perception(root,registry,ready,identity,
            a.perception_version,sha256_file(a.freeze),sha256_file(a.decision),True)
        directory=root/development_release;spec=read(directory/'release.json')
        _,run,_=load_adaptation(ready['perception_run'])
        training_summary=read(Path(ready['perception_run'])/'summary.json')
        step=run.get('selected_checkpoint_step',run['steps'])
        exposure=checkpoint_exposure(ready['perception_run'],step)
        spec.update(selected_checkpoint_step=step,completed_source_execution_steps=run['steps'],
            available_new_rows=run['new_rows'],available_replay_rows=run['replay_rows'],
            unique_selected_checkpoint_rows_seen=exposure['unique_total_rows_seen'],
            unique_new_rows_seen=exposure['unique_new_rows_seen'],unique_replay_rows_seen=exposure['unique_replay_rows_seen'],
            optimizer_new_draws=exposure['selected_new_draws'],optimizer_replay_draws=exposure['selected_replay_draws'],
            training_rows_definition='Available unique cumulative manifest rows; actual selected-checkpoint exposure is separately counted.',
            training_selection_arm=run['arm'],training_seed=run['seed'],
            selection_arm_uses_GT_for_ranking=run['arm']=='GTEnv3072',
            completed_source_training_elapsed_seconds=training_summary['elapsed_seconds'],
            selected_checkpoint_training_elapsed_seconds=training_summary.get('selected_checkpoint_active_seconds',training_summary['elapsed_seconds']),
            training_bitwise_deterministic=run['strict_bitwise_determinism'],
            source_training_implementation_sha256=run['source_sha256'],
            source_new_manifest_sha256=run['artifact_sha256']['new_manifest.jsonl'],
            loss_intervention=run.get('loss_intervention',{}),
            source_protocol_sha256=run['protocol_sha256'],source_exposure_selected_ID_sha256=exposure['unique_selected_ID_sha256'],
            scope='Dev-selected checkpoint passed prospectively frozen same-map neural confirmation. Complete original replay membership remains external. Online GP pair acceptance and human-wheel/hardware checks are separate.')
        save(directory/'release.json',spec)
        registry['releases'][development_version]['repository_release_manifest_sha256']=sha256_file(directory/'release.json')
        registry['active_development_version']=development_version
    if not decision['new_online_pipeline_accepted']:
        if development_release:save(registry_path,registry)
        save(a.output,dict(version='GP-event-publication-1',online_pointer_unchanged=True,
            development_release=development_release,source_decision_sha256=sha256_file(a.decision),
            new_online_pipeline_accepted=False,reason=decision['reason']))
        print('NO ACCEPTED GP ONLINE PAIR; existing pointer retained',flush=True);return
    candidates={v['name']:v for v in freeze['review_candidates']}
    published={}

    def publish_pair(label,runtime_name,identity,gp_source,rf_source,event_source,audit_source,release_relative,rf_confirmed):
        gp_source,rf_source=Path(gp_source),Path(rf_source)
        relative='models/review/'+runtime_name;destination=root/relative
        if destination.exists():raise ValueError('preserve an existing versioned GP release')
        sources=dict(primary=gp_source,GP_only=gp_source,RF_only=rf_source)
        pins={}
        for family,source in sources.items():
            if family=='RF_only'and not source.exists():continue
            copy_bundle(source,destination/family,identity)
            pins[family]=dict(path=relative+'/'+family,bundle_manifest_sha256=sha256_file(source/'bundle_manifest.json'),
                independent_confirmation_evaluated=family!='RF_only'or rf_confirmed,
                control_scope='GP_only aliases the accepted GP pair; RF_only is a diagnostic comparison and cannot replace the GP default.')
        for source,name in [(Path(event_source),'recording_policy.json'),(Path(audit_source),'exploration_policy.json')]:
            shutil.copyfile(source,destination/name)
            if sha256_file(source)!=sha256_file(destination/name):raise ValueError('published policy bytes changed')
        model=SupportAwareReview(destination/'primary',perception_identity=identity)
        event=read(destination/'recording_policy.json');audit=read(destination/'exploration_policy.json')
        if (event['bundle_manifest_sha256']!=pins['primary']['bundle_manifest_sha256']
                or audit['bundle_manifest_sha256']!=pins['primary']['bundle_manifest_sha256']
                or event.get('test_only')or event.get('continuous_failure_recording')is not True):
            raise ValueError('GP recording/exploration pair changed')
        result=review['results'][label]
        save(destination/'adoption.json',dict(version='published-GP-event-adoption-1',
            review_name=label,perception_identity=identity,GP_default_is_user_directed=True,
            source_decision_sha256=sha256_file(a.decision),source_freeze_sha256=sha256_file(a.freeze),
            supported_quality_road_macro_MAE=result['supported_quality_road_macro_MAE'],
            supported_interval90_coverage=result['supported_interval90_road_macro_coverage'],
            weighted_error_recall=result['review']['utility_recall'],
            selected_supported_error_precision=result['selected_supported_error_precision'],
            gates=result['gates'],quality_columns=len(model.quality_columns),error_columns=len(model.error_columns),
            default_GT_audit_recording_enabled=False,automatic_training_admission=False,
            live_connection_validation_recorded_separately=True))
        pointer=dict(version='online-review-runtime-1',runtime_version=runtime_name,
            perception_release=release_relative,review_root=relative,event_policy=relative+'/recording_policy.json',
            exploration_policy=relative+'/exploration_policy.json',perception_identity=identity,
            bundle_manifest_sha256=pins['primary']['bundle_manifest_sha256'],
            recording_policy_sha256=sha256_file(destination/'recording_policy.json'),
            exploration_policy_sha256=sha256_file(destination/'exploration_policy.json'),
            source_adoption_decision_sha256=sha256_file(a.decision),
            default_GT_audit_recording_enabled=False,automatic_training_admission=False,uses_online_ground_truth=False)
        published[label]=dict(pointer=pointer,pins=pins,relative=relative)

    parent=freeze['perception_models']['parent_r2']['perception_identity']
    parent_release=next(entry['repository_model_release']for entry in registry['releases'].values()
        if entry.get('checkpoint_sha256')==parent['checkpoint_sha256']and entry.get('adaptation_run_sha256')==parent['adaptation_run_sha256'])
    if decision['parent_GP_fallback_accepted']:
        parent_bundle=Path(candidates['parent_GP']['bundle']);rf=parent_bundle.parent/'RF_only'
        if rf.exists():verify_repository_bundle(rf,root)
        publish_pair('parent_GP',a.runtime_version+'-parent-r2',parent,parent_bundle,rf,
            freeze['parent_recording_policy'],freeze['parent_exploration_policy'],parent_release,False)
    if decision['online_review_name']=='selected_GP':
        selected=freeze['perception_models']['selected']['perception_identity']
        selected_release=development_release if selected!=parent else parent_release
        if selected_release is None:raise ValueError('accepted neural source was not exported')
        publish_pair('selected_GP',a.runtime_version,selected,ready['bundles']['GP'],ready['bundles']['RF'],
            freeze['selected_recording_policy'],freeze['selected_exploration_policy'],selected_release,True)
    active=published[decision['online_review_name']]
    for name,pair in published.items():
        record=dict(perception_release=pair['pointer']['perception_release'],review_bundles={
            {'GP_only':'GP','RF_only':'RF'}.get(k,k):v for k,v in pair['pins'].items()})
        if pair is not active and record not in history:history.append(record)
    catalog.update(perception_version=Path(active['pointer']['perception_release']).name,
        perception_release=active['pointer']['perception_release'],reference_review_bundle=active['pins']['primary']['path'],
        review_bundle_manifest_sha256=active['pins']['primary']['bundle_manifest_sha256'],
        reference_adoption=active['relative']+'/adoption.json',historical_runtimes=history,
        comparison_review_bundles={k:v for k,v in active['pins'].items()if k!='primary'},
        reference_status='GP-default pair accepted on fresh same-map data; native event-only monitoring and actual hardware evidence are separate.')
    save(registry_path,registry);save(catalog_path,catalog)
    for pair in published.values():
        manifest=root/'models/online'/(pair['pointer']['runtime_version']+'.json')
        if manifest.exists():raise ValueError('preserve a versioned online pointer')
        save(manifest,pair['pointer']);event_runtime(manifest,root)
    save(old_pointer_path,active['pointer']);event_runtime(old_pointer_path,root)
    save(a.output,dict(version='GP-event-publication-1',published_utc=datetime.now(timezone.utc).isoformat(),
        new_online_pipeline_accepted=True,active_runtime=active['pointer']['runtime_version'],
        active_perception=Path(active['pointer']['perception_release']).name,
        active_development_version=registry['active_development_version'],development_release=development_release,
        published_runtimes=[v['pointer']['runtime_version']for v in published.values()],
        source_decision_sha256=sha256_file(a.decision),source_sha256=sha256_file(Path(__file__)),
        catalog_sha256=sha256_file(catalog_path),registry_sha256=sha256_file(registry_path),
        online_manifest_sha256=sha256_file(old_pointer_path),live_validation_completed=False,
        scope='Exact frozen inference artifacts only; no original RGB, GT, optimizer or complete training ledger is published.'))
    print('PUBLISHED GP DEFAULT',active['pointer']['runtime_version'],flush=True)


if __name__=='__main__':main()
