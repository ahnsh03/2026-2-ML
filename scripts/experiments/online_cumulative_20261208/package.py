"""Bind the completed GP-arm checkpoint, one route-free GP and both recorder policies."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from quality_estimation.compact_environment import descriptor_names, raw_columns

REPO = Path(__file__).resolve().parents[3]
NN = 'm-v6-cumulative-gp3-20261208'
GP = 'gp-cumulative-joint28-20261208'


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package(staging, model):
    evidence = read(staging/'validation.json')
    identity = evidence['identity']
    checkpoint = model/'checkpoint.pt'
    assert digest(checkpoint) == identity['checkpoint_sha256']
    assert digest(model/'run.json') == (model/'_SUCCESS').read_text().strip() == identity['adaptation_run_sha256']
    protocol = read(model/'protocol.json')
    lineage = protocol['parent_perception_identity']
    assert protocol['steps'] == 18000
    release = Path('models/perception') / NN
    review = Path('models/review') / GP
    dest, review_root = REPO/release, REPO/review
    primary = review_root/'primary'
    env = primary/'environment'
    env.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(checkpoint, dest/'checkpoint.pt')
    write(dest/'release.json', dict(schema_version='public-perception-release-1', version=NN,
        architecture='TwinLiteNetPlus Medium',checkpoint='checkpoint.pt',perception_weights='model_state_dict',
        inference_only=True,perception_identity=identity,parent_checkpoint_sha256=lineage['checkpoint_sha256'],
        training_selection_arm='GP',cumulative_round=3,cumulative_new_labels=12288,selected_checkpoint_step=18000,
        source_weights_index='docs/experiments/controlled-202612/cumulative-weights.csv'))
    registry_path = REPO/'config/perception_releases.json'
    registry = read(registry_path)
    registry['releases'][NN] = dict(kind='adaptation',checkpoint_sha256=identity['checkpoint_sha256'],
        adaptation_run_sha256=identity['adaptation_run_sha256'],parent_checkpoint_sha256=lineage['checkpoint_sha256'],
        repository_model_release=str(release),repository_release_manifest_sha256=digest(dest/'release.json'))
    registry['active_development_version'] = NN
    write(registry_path,registry)

    for name in ['joint_gp.npz','calibration.json']:
        shutil.copyfile(staging/name,primary/name)
    with np.load(primary/'joint_gp.npz',allow_pickle=False) as z:
        features=z['feature_names_'].tolist()
        assert str(z['checkpoint_sha256_']) == identity['checkpoint_sha256'] and len(features)==28
    a = read(staging/'appearance.json')
    np.savez_compressed(env/'compact_state.npz',mean=a['mean'],scale=a['scale'],centers=a['centers'],distance_limits=a['limits'])
    write(env/'environment_manifest.json',dict(version='compact-RGB-appearance-1',representation='photometric8',
        ordered_features=raw_columns('photometric8'),descriptor_names=descriptor_names('photometric8'),
        profile=evidence['profile'],regions_sha256=evidence['regions_sha256'],k=5,
        appearance_labels=['dark-0','dark-1','mixed-2','bright-3','bright-4'],coarse_brightness_edges=a['brightness_edges'],
        artifact_sha256={'compact_state.npz':digest(env/'compact_state.npz')}))
    target=dict(lane_iou='whole frame lane intersection / union, corrected GT',visible_near_far_minimum_GT=200,
        near_far_minimum_prediction=50,upper_hood_minimum_prediction=100,minimum_match_fraction=.8,
        critical='near FN or near FP or upper/hood FP',far='visible far FN or FP')
    write(primary/'policy.json',dict(mode='conditional_iou',beta=0,grouping='RGB-appearance',
        group_map=[0,0,1,2,2],ood_group=3,cutoffs=[.5,.7,.7,.6],utility_weights=[1,.25,.5],
        score='gated calibration percentile of predicted weighted near/far/upper-hood errors'))
    names=['joint_gp.npz','calibration.json','policy.json','environment/environment_manifest.json','environment/compact_state.npz']
    write(primary/'bundle_manifest.json',dict(version='joint28-stream-review-1',perception_identity=identity,
        quality_kind='GP',error_kind='GP',ordered_features=features,profile=evidence['profile'],
        regions_sha256=evidence['regions_sha256'],conditional_iou_file='policy.json',review_target_definition=target,
        review_target_definition_sha256=hashlib.sha256(json.dumps(target,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        training_rgb_input_transform={'kind':'JPEG quality 90'},artifact_sha256={n:digest(primary/n) for n in names}))
    bundle_hash = digest(primary/'bundle_manifest.json')
    common = dict(perception_checkpoint_sha256=identity['checkpoint_sha256'],bundle_manifest_sha256=bundle_hash,
        uses_online_ground_truth=False,automatic_training_admission=False)
    cal = read(primary/'calibration.json')
    write(review_root/'recording_policy.json',dict(**common,version='review-recording-policy-1',
        review_policy_sha256=digest(primary/'policy.json'), entry_score=cal['entry'],exit_score=cal['exit'],
        consecutive_frames=2,exit_consecutive_frames=3,continuous_failure_recording=True,cooldown_seconds=0.,
        maximum_prediction_gap_seconds=3.,calibration_rows=evidence['calibration']))
    write(review_root/'exploration_policy.json',dict(**common,version='GP-label-acquisition-policy-1',enabled=True,
        information_gain_threshold_nats=cal['audit_nats'],cooldown_seconds=60.,quota_period_seconds=600.,
        maximum_requests_per_period=4,consecutive_frames=2,pending_anchor_limit=16,
        declares_perception_failure=False,GT_labels_observed_online=False,calibration_rows=evidence['calibration']))
    write(review_root/'adoption.json',dict(**evidence,choice='Cumulative GP3 endpoint, one fixed route-free joint28 model',
        calibration_scope='Previously admitted labels; road-disjoint fit, calibration, diagnostic. No final-test fit.',
        held_metric_scope='Pointwise diagnostic, excluding sites in GP admissions; not a live episode rate.'))
    runtime=dict(version='online-review-runtime-1',runtime_version=GP,perception_release=str(release),
        review_root=str(review),event_policy=str(review/'recording_policy.json'),exploration_policy=str(review/'exploration_policy.json'),
        perception_identity=identity,bundle_manifest_sha256=bundle_hash,recording_policy_sha256=digest(review_root/'recording_policy.json'),
        exploration_policy_sha256=digest(review_root/'exploration_policy.json'),source_adoption_decision_sha256=digest(review_root/'adoption.json'),
        default_GT_audit_recording_enabled=False,automatic_training_admission=False,uses_online_ground_truth=False)
    catalog_path=REPO/'models/catalog.json'
    catalog=read(catalog_path)
    if catalog['perception_version'] != NN:
        old={'primary':dict(path=catalog['reference_review_bundle'],bundle_manifest_sha256=catalog['review_bundle_manifest_sha256'])}
        old.update({k.removesuffix('_only'):v for k,v in catalog['comparison_review_bundles'].items()})
        catalog['historical_runtimes'].append(dict(perception_release=catalog['perception_release'],review_bundles=old,
                                                   operational_evidence=catalog.pop('online_operational_evidence')))
    catalog.update(perception_version=NN,perception_release=str(release),reference_review_bundle=str(review/'primary'),
        reference_adoption=str(review/'adoption.json'),review_bundle_manifest_sha256=bundle_hash,comparison_review_bundles={},
        reference_status='Controlled cumulative GP arm, endpoint 3; single checkpoint-matched joint GP with road-disjoint calibration.')
    write(catalog_path,catalog)
    write(REPO/'models/online'/f'{GP}.json',runtime)
    write(REPO/'models/online/current.json',runtime)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('staging',type=Path)
    parser.add_argument('model',type=Path)
    args=parser.parse_args()
    package(args.staging,args.model)
