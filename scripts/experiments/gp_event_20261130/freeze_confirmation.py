"""Pin the latest-Dev choice and GP default before any fresh capture."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json

from common.bridge import sha256_file
from quality_estimation.perception_identity import identity_from_adaptation, load_adaptation
from quality_estimation.support_aware_review import SupportAwareReview


def read(path):
    return json.loads(Path(path).read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['study', 'parent-run', 'parent-bundle', 'parent-policies', 'selected-ready', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve the confirmation freeze')
    s = a.study
    c = s / 'confirmation'
    if list(c.glob('*_before.json')) or list((c / 'runs').glob('*')):
        raise ValueError('fresh capture has already started')
    selected = read(a.selected_ready)
    if selected['status'] != 'ready_before_new_confirmation' or selected['new_confirmation_accessed']:
        raise ValueError('selected pipeline is not ready before confirmation')
    choice_path = s / 'protocol/neural_development_choice.json'
    choice = read(choice_path)
    if selected['perception_identity'] != choice['selected']['perception_identity']:
        raise ValueError('review refit changed the latest-Dev neural winner')
    parent = identity_from_adaptation(a.parent_run)
    chosen = identity_from_adaptation(selected['perception_run'])
    if chosen != selected['perception_identity']:
        raise ValueError('selected neural run changed')
    if chosen!=parent and choice['selected'].get('passes')is not True:
        raise ValueError('the new neural checkpoint did not pass development retention')
    if choice['gates_sha256']!=sha256_file(s/'protocol/neural_development_gates.json'):
        raise ValueError('development retention gates changed after selection')
    for relative, digest in selected['artifact_sha256'].items():
        if sha256_file(Path(selected['stage']) / relative) != digest:
            raise ValueError('prepared review artifact changed: ' + relative)
    candidates = []
    inventory = {}
    settings = [('selected_GP', Path(selected['bundles']['GP']), chosen, 'packs_selected'),
                ('selected_RF', Path(selected['bundles']['RF']), chosen, 'packs_selected'),
                ('parent_GP', a.parent_bundle, parent, 'packs_parent')]
    for name, bundle, identity, pack_dir in settings:
        model = SupportAwareReview(bundle, perception_identity=identity)
        if (bundle / '_SUCCESS').read_text().strip() != sha256_file(bundle / 'bundle_manifest.json'):
            raise ValueError('review bundle is incomplete')
        if model.policy['mode'] != 'supported_utility' or model.policy['beta'] != 0:
            raise ValueError('mean review and independent uncertainty exploration must remain separate')
        if name != 'selected_RF' and (model.kind != 'GP' or model.error_kind != 'GP'):
            raise ValueError('primary and fallback must both be GP')
        candidates.append(dict(name=name, bundle=str(bundle),
            bundle_manifest_sha256=sha256_file(bundle / 'bundle_manifest.json'),
            perception_identity=identity, pack=str(c / pack_dir / 'confirmation.npz'),
            diagnostic_only=name == 'selected_RF'))
        inventory[str(bundle / 'bundle_manifest.json')] = sha256_file(bundle / 'bundle_manifest.json')
    for label, directory, identity in [('selected', Path(selected['recording_policy']).parent, chosen),
                                       ('parent', a.parent_policies, parent)]:
        bundle_digest = next(v['bundle_manifest_sha256'] for v in candidates
                             if v['name'] == ('selected_GP' if label == 'selected' else 'parent_GP'))
        for filename in ['recording_policy.json', 'exploration_policy.json']:
            path = directory / filename
            policy = read(path)
            if (policy['perception_checkpoint_sha256'] != identity['checkpoint_sha256']
                    or policy['bundle_manifest_sha256'] != bundle_digest):
                raise ValueError('recording/exploration model pair changed')
            inventory[str(path)] = sha256_file(path)
    gates_path = s / 'protocol/fresh_confirmation_gates.json'
    plan = c / 'plan_frozen.json'
    gates = read(gates_path)
    if gates['plan_sha256'] != sha256_file(plan):
        raise ValueError('fresh geometry or gates changed')
    repo = Path(__file__).resolve().parents[3]
    implementations = [
        'scripts/experiments/gp_event_20261130/choose_latest_perception.py',
        'scripts/experiments/gp_event_20261130/assess_review.py',
        'scripts/experiments/gp_event_20261130/assess_neural.py',
        'scripts/experiments/gp_event_20261130/freeze_confirmation.py',
        'scripts/experiments/gp_event_20261130/calibrate_event_policies.py',
        'scripts/experiments/gp_event_20261130/decide_adoption.py',
        'scripts/experiments/final_cycle_20261129/select_review.py',
        'scripts/experiments/final_cycle_20261129/assess_review.py',
        'scripts/experiments/scene_cycle_20261128/assess_confirmation.py',
        'scripts/experiments/roi9_drive_20261126/collect.py',
        'scripts/experiments/scene_cycle_20261128/register_cohort.py',
        'scripts/experiments/environment_cycle_20261127/environment_features.py',
        'scripts/experiments/roi9_gp_20261125/extract.py',
        'src/quality_estimation/review_targets.py', 'src/quality_estimation/perception_data.py',
        'src/quality_estimation/region_candidates.py', 'src/quality_estimation/spatial_gp.py',
        'src/quality_estimation/support_aware_review.py', 'src/quality_estimation/evaluate_cached_perception.py',
        'src/quality_estimation/support_review_selection.py','src/quality_estimation/evidence_metrics.py',
        'src/quality_estimation/region_feature_views.py','src/quality_estimation/selected_region_features.py',
        'src/quality_estimation/roi10.py','src/quality_estimation/spatial_features.py',
        'src/quality_estimation/labels.py','src/quality_estimation/scene_environment.py',
        'src/quality_estimation/rgb_encoding.py','src/common/bridge.py',
        'src/quality_estimation/native.py','src/quality_estimation/build_dataset.py',
        'src/quality_estimation/road_structure_features.py',
        'src/camera_semantic_perception/geometry.py',
    ]
    complete=read(s/'reports/long_adaptation_complete.json')
    matched_step=choice['selected'].get('step',18000) or 18000
    controls=[]
    for arm in complete['records']:
        if arm['arm']not in ['GP3072','Random3072']:continue
        for step in sorted({matched_step,18000}):
            item=next(v for v in arm['candidates']if v['step']==step)
            name=arm['arm']+'_step'+str(step)
            controls.append(dict(name=name,selection_arm=arm['arm'],step=step,run=item['run'],
                perception_identity=identity_from_adaptation(item['run']),
                pack=str(c/('packs_'+name)/'confirmation.npz'),diagnostic_only=True,
                scope='Predeclared matched GP-vs-random neural comparison; cannot replace the primary using confirmation outcomes.'))
            inventory[str(Path(item['run'])/'run.json')]=sha256_file(Path(item['run'])/'run.json')
    result = dict(version='gp-event-model-policy-freeze-1', frozen_utc=datetime.now(timezone.utc).isoformat(),
        confirmation_not_collected_at_freeze=True, latest_development_is_opened_old_confirmation=True,
        confirmation_plan_sha256=sha256_file(plan), gates_sha256=sha256_file(gates_path), gates=gates,
        latest_neural_choice_sha256=sha256_file(choice_path),
        selected_ready_sha256=sha256_file(a.selected_ready), selected_ready=str(a.selected_ready),
        perception_models=dict(selected=dict(run=selected['perception_run'], perception_identity=chosen),
                               parent_r2=dict(run=str(a.parent_run), perception_identity=parent)),
        review_candidates=candidates, primary_review_name='selected_GP', parent_review_name='parent_GP',
        neural_controls=controls,matched_neural_control_step=matched_step,
        training_bank_parity_sha256=sha256_file(s/'reports/GP_random_bank_parity.json'),
        diagnostic_control_name='selected_RF', artifact_sha256=inventory,
        selected_recording_policy=selected['recording_policy'], selected_exploration_policy=selected['exploration_policy'],
        parent_recording_policy=str(a.parent_policies / 'recording_policy.json'),
        parent_exploration_policy=str(a.parent_policies / 'exploration_policy.json'),
        implementation_sha256={name: sha256_file(repo / name) for name in implementations},
        fallback_rule='Use the declared parent GP if the selected neural+GP pair fails; never substitute RF or another checkpoint using fresh outcomes.',
        scope='Fresh same-map confirmation; no full-FOV, city-transfer, safety or physical-visibility claim.')
    # Pin full source execution identities, not merely checkpoint bytes.
    for item in result['perception_models'].values():
        load_adaptation(item['run'])
        inventory[str(Path(item['run']) / 'run.json')] = sha256_file(Path(item['run']) / 'run.json')
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('FROZEN BEFORE FRESH CAPTURE', result['frozen_utc'], flush=True)


if __name__ == '__main__':
    main()
