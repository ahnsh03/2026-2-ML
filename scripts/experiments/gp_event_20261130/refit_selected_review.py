"""Refit the fixed GP recipes against the Dev-chosen neural checkpoint.

Run in the GPU development image with the repository and local data mounted.
RGB environment models are reused; neural-output features and GT labels are
recomputed for this exact checkpoint. RF is a matched reference, not the default.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

from common.bridge import sha256_file
from quality_estimation.perception_identity import identity_from_adaptation
from quality_estimation.spatial_identity import validate_pack_perception


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def choose_error_view(core, support):
    """Predeclared compact tie rule, applied within one model family on Dev."""
    for result in [core,support]:
        if result['review']['utility_road_macro'] is None or result['review']['near_error_road_macro'] is None:
            raise ValueError('Dev lacks supported errors for the feature decision')
    compact=(core['review']['utility_road_macro']>=support['review']['utility_road_macro']-.005
             and core['review']['near_error_road_macro']>=support['review']['near_error_road_macro']-.01)
    return 'core'if compact else'support'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['choice', 'fit-index', 'development-index', 'calibration-index',
                 'reference-bundle', 'environment-fit', 'development-environment', 'assessment-gates', 'output', 'data-root']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--environment-key', required=True)
    p.add_argument('--search-seed', type=int, default=301129)
    a = p.parse_args()
    out = a.output
    if out.exists():
        raise ValueError('preserve previous model fits and source receipts')
    out.mkdir(parents=True)
    (out / 'logs').mkdir()
    root = Path(__file__).resolve().parents[3]
    chosen = read(a.choice)['selected']
    run = Path(chosen['run'])
    identity = identity_from_adaptation(run)
    if identity != chosen['perception_identity']:
        raise ValueError('chosen neural checkpoint changed')
    save(out / 'perception_identity.json', identity)
    reference = read(a.reference_bundle / 'bundle_manifest.json')
    for name in ['weather.npz', 'lighting.npz', 'presence.npz', 'transforms.npz']:
        if sha256_file(a.environment_fit / name) != sha256_file(a.reference_bundle / 'environment' / name):
            raise ValueError('the reused RGB environment model changed: ' + name)
    views = dict(quality_fixed=dict(columns=reference['quality_columns'], tasks=['quality']),
                 review_fixed=dict(columns=reference['error_columns'], tasks=['errors']),
                 review_core=dict(columns=reference['quality_columns'],tasks=['errors']))
    save(out / 'views.json', views)
    save(out / 'base_features.json', dict(selected=dict(GP=dict(columns=reference['quality_columns']))))
    index = dict(quality_fit=read(a.fit_index)['quality_fit'],
                 development=next(iter(read(a.development_index).values())))
    cal_index = read(a.calibration_index)
    index.update({k: v for k, v in cal_index.items() if k.startswith('calibration')})
    if len(index) < 3:
        raise ValueError('separate calibration membership is required')
    ids = {k: {r['sample_id'] for r in part['rows']} for k, part in index.items()}
    for left in index:
        for right in index:
            if left != right and ids[left] & ids[right]:
                raise ValueError('fit/Dev/Cal membership overlaps')
    source_index = out / 'index_frozen.json'
    save(source_index, index)
    save(out / 'design.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
        choice_sha256=sha256_file(a.choice), reference_bundle_sha256=sha256_file(a.reference_bundle / 'bundle_manifest.json'),
        fixed_columns={k: len(v['columns']) for k, v in views.items()},
        within_family_error_view_choice='Choose49-column core if Dev utility-road-macro recall is within.005 and near-road-macro recall within.01 of69-column support; otherwise use support. GP family remains the user-directed default.',
        source_sha256=sha256_file(Path(__file__)), new_confirmation_accessed=False,
        environment_fit_sha256=sha256_file(a.environment_fit / 'fit_complete.json'),
        rgb_environment_reused=True, online_RGB_transform='decode original JPEG once'))

    def call(label, script, *arguments):
        command = [sys.executable, '-B', '-u', str(root / script), *map(str, arguments)]
        with (out / 'logs' / (label + '.log')).open('x') as stream:
            subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT, check=True)
        print('COMPLETE', label, datetime.now(timezone.utc).isoformat(), flush=True)

    packs = out / 'packs'
    call('extract', 'scripts/experiments/roi9_gp_20261125/extract.py',
        '--index', source_index, '--data-root', a.data_root, '--adaptation-run', run,
        '--output', packs, '--device', 'cuda', '--batch-size', '1', '--jpeg-quality', '90')
    parts, receipts = [], []
    for name in index:
        if not name.startswith('calibration'):
            continue
        path = packs / (name + '.npz')
        receipt = read(path.with_suffix('.json'))
        validate_pack_perception(receipt, identity, 'model_state_dict')
        if receipt['sha256'] != sha256_file(path):
            raise ValueError('calibration pack changed')
        with np.load(path) as z:
            parts.append({k: z[k] for k in z.files})
        receipts.append(dict(pack_sha256=sha256_file(path), receipt_sha256=sha256_file(path.with_suffix('.json'))))
    cal = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    for key in ['ids', 'pixel_sha256', 'input_pixel_sha256']:
        if len(np.unique(cal[key])) != len(cal[key]):
            raise ValueError('duplicate calibration ' + key)
    cal_pack = out / 'calibration_combined.npz'
    np.savez_compressed(cal_pack, **cal)
    schema = packs / 'schema.json'
    save(cal_pack.with_suffix('.json'), dict(sha256=sha256_file(cal_pack), perception_identity=identity,
        checkpoint_sha256=identity['checkpoint_sha256'], perception_weights='model_state_dict',
        rows=len(cal['ids']), role='calibration_only',
        rgb_input_transform=dict(kind='opencv_jpeg_roundtrip', quality=90), sources=receipts))
    # Pixel identity is stronger than ID identity across historical collectors.
    populations = []
    for path in [packs / 'quality_fit.npz', packs / 'development.npz', cal_pack]:
        with np.load(path) as z:
            populations.append(set(z['pixel_sha256'].tolist()))
    if any(populations[i] & populations[j] for i in range(3) for j in range(i)):
        raise ValueError('fit/Dev/Cal decoded pixels overlap')
    models = out / 'models'
    call('fit', 'scripts/experiments/scene_cycle_20261128/fit_review_models.py',
        '--study', out, '--fit-pack', packs / 'quality_fit.npz', '--schema', schema,
        '--identity', out / 'perception_identity.json', '--base-features', out / 'base_features.json',
        '--view-config', out / 'views.json', '--output', models, '--budget', '12',
        '--search-seeds', a.search_seed, '--search-methods', 'random')
    tags = ['quality_fixed_quality_' + family for family in ['GP', 'RF']] + [
        view+'_errors_'+family for view in ['review_fixed','review_core']for family in ['GP','RF']]
    compiled = out / 'compiled_models'
    call('compile', 'scripts/experiments/final_cycle_20261129/compile_inputs.py',
        '--models', models, '--schema', schema, '--verification-pack', packs / 'development.npz',
        '--tags', *tags, '--output', compiled)
    settings = dict(mode='supported_utility', grouping='global', beta=0., balanced_floor=0.,
        audit_fraction=.1, information_fraction=0., information_mode='pointwise',
        utility_weights=[1., .25, .5], perception_identity=identity)
    policy = out / 'fixed_review_policy.json'
    save(policy, settings)
    candidate_bundles = {}
    for family in ['GP', 'RF']:
        for suffix,view in [('support','review_fixed'),('core','review_core')]:
            name=family+'_'+suffix
            destination=out/'development_bundles'/name
            destination.parent.mkdir(exist_ok=True)
            call('bundle_'+name,'scripts/experiments/scene_cycle_20261128/build_support_bundle.py',
                '--models',compiled,'--environment-fit',a.environment_fit,'--cal-pack',cal_pack,
                '--schema',schema,'--policy',policy,'--output',destination,
                '--quality-tag','quality_fixed_quality_'+family+'_compiled',
                '--error-tag',view+'_errors_'+family+'_compiled',
                '--environment-key',a.environment_key,'--interval-method','road_envelope',
                '--purpose','frozen_confirmation_candidate')
            candidate_bundles[name]=destination
    development_inputs=out/'development_assessment_inputs.json'
    save(development_inputs,dict(gates=read(a.assessment_gates),review_candidates=[
        dict(name=name,pack=str(packs/'development.npz'),bundle=str(bundle),
             bundle_manifest_sha256=sha256_file(bundle/'bundle_manifest.json'),perception_identity=identity)
        for name,bundle in candidate_bundles.items()]))
    call('development_features','scripts/experiments/gp_event_20261130/assess_review.py',
        '--freeze',development_inputs,'--source-index',source_index,
        '--environment-features',a.development_environment,'--schema',schema,
        '--role','development','--output',out/'development_assessment')
    assessed=read(out/'development_assessment/summary.json')['results']
    decisions={family:choose_error_view(assessed[family+'_core'],assessed[family+'_support'])for family in ['GP','RF']}
    save(out/'error_feature_choice.json',dict(selected=decisions,
        development_assessment_sha256=sha256_file(out/'development_assessment/summary.json'),
        fresh_confirmation_accessed=False,GP_default_is_user_directed=True,
        tolerance=dict(utility_road_macro=.005,near_error_road_macro=.01)))
    bundles={}
    def link_or_copy(source,target):
        try:return os.link(source,target)
        except OSError:return shutil.copyfile(source,target)
    for family,suffix in decisions.items():
        source=candidate_bundles[family+'_'+suffix]
        destination=out/'bundles'/('primary'if family=='GP'else'RF_only')
        shutil.copytree(source,destination,copy_function=link_or_copy)
        for path in source.rglob('*'):
            if path.is_file()and sha256_file(path)!=sha256_file(destination/path.relative_to(source)):
                raise ValueError('selected feature bundle changed during publication')
        bundles[family]=str(destination)
    policies = out / 'event_policies'
    call('event_policies', 'scripts/experiments/gp_event_20261130/calibrate_event_policies.py',
        '--bundle', bundles['GP'], '--cal-pack', cal_pack, '--schema', schema, '--output', policies)
    report = dict(status='ready_before_new_confirmation', created_utc=datetime.now(timezone.utc).isoformat(),
        perception_run=str(run), perception_identity=identity, stage=str(out),
        fit_pack=str(packs / 'quality_fit.npz'), development_pack=str(packs / 'development.npz'),
        calibration_pack=str(cal_pack), schema=str(schema), bundles=bundles,
        error_feature_choice_sha256=sha256_file(out/'error_feature_choice.json'),
        recording_policy=str(policies / 'recording_policy.json'),
        exploration_policy=str(policies / 'exploration_policy.json'),
        design_sha256=sha256_file(out / 'design.json'), source_sha256=sha256_file(Path(__file__)),
        new_confirmation_accessed=False)
    report['artifact_sha256'] = {str(path.relative_to(out)): sha256_file(path)
        for path in [packs / 'quality_fit.npz', packs / 'development.npz', cal_pack, schema,
                     out / 'error_feature_choice.json', out / 'development_assessment/summary.json',out / 'views.json',
                     policies / 'recording_policy.json', policies / 'exploration_policy.json',
                     *[Path(v) / 'bundle_manifest.json' for v in bundles.values()]]}
    save(out / 'ready.json', report)
    (out / '_SUCCESS').write_text(sha256_file(out / 'ready.json') + '\n')
    print('SELECTED GP/RF REFIT READY', flush=True)


if __name__ == '__main__':
    main()
