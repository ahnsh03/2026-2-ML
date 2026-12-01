"""Export a confirmed development NN without changing the online runtime.

The parent is resolved from the executed lineage, never a hardcoded historical
version. GP pairing and native deployment are separate decisions.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import re
import shutil

from common.bridge import sha256_file
from quality_estimation.downstream_adoption import judge
from quality_estimation.perception_identity import (
    identity_from_adaptation, load_adaptation, resolve_public_perception)
from quality_estimation.training_exposure import checkpoint_exposure


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def confirmed_candidate(study):
    """Recheck the sealed choice and both development/confirmation guards."""
    study = Path(study)
    choice_path = study / 'protocol/perception_Dev_choice_v1.json'
    report_path = study / 'reports/perception_confirmation_v1.json'
    opening_path = study / 'protocol/confirmation_outcome_opening_v1.json'
    gates_path = study / 'protocol/downstream_gates_v1.json'
    choice, report, opening, gates = map(read, [choice_path, report_path, opening_path, gates_path])
    digest = sha256_file(choice_path)
    if (report['choice_sha256'] != digest or opening['choice_sha256'] != digest
            or report['outcome_opening_sha256'] != sha256_file(opening_path)
            or choice['gates_sha256'] != sha256_file(gates_path)
            or not report['confirmation_did_not_reselect']
            or not report['selected_NN_passes_confirmation']):
        raise ValueError('no confirmed, sealed development NN is eligible')
    selected = choice['selected']
    if (selected['arm'] != report['Dev_selected_arm']
            or selected['step'] != choice['common_step']
            or selected['step'] != report['common_step']
            or selected['perception_identity'] != report['selected_perception_identity']
            or selected['perception_identity'] != opening['selected_identity']):
        raise ValueError('confirmation differs from the sealed development choice')
    record = next(r for r in report['candidates'] if r['arm'] == selected['arm'])
    development = judge(choice['parent']['condition'], selected['condition'],
        choice['parent']['legacy_retention'], selected['legacy_retention'], gates)
    confirmation = judge(report['parent_condition'], record['condition'],
        choice['parent']['legacy_retention'], selected['legacy_retention'], gates)
    if (not development['passes'] or not confirmation['passes']
            or development != selected['decision'] or confirmation != record['decision']
            or record['perception_identity'] != selected['perception_identity']):
        raise ValueError('reported neural guards do not recompute')
    return selected, report


def parent_version(registry, identity):
    matches = [name for name, item in registry['releases'].items()
        if item.get('checkpoint_sha256') == identity['checkpoint_sha256']
        and item.get('adaptation_run_sha256') == identity['adaptation_run_sha256']]
    if len(matches) != 1:
        raise ValueError('executed parent must match exactly one registered release')
    return matches[0]


def publish(study, repo, version, output):
    study, repo, output = Path(study), Path(repo).resolve(), Path(output)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}', version):
        raise ValueError('simple version name required')
    if output.exists():
        raise ValueError('preserve the original publication receipt')
    selected, report = confirmed_candidate(study)
    checkpoint, run, _ = load_adaptation(selected['run'])
    identity = identity_from_adaptation(selected['run'])
    if identity != selected['perception_identity']:
        raise ValueError('executed neural weights changed')
    freeze = read(study / 'protocol/main_training_freeze_v1.json')
    if run['parent_perception_identity'] != freeze['parent_identity']:
        raise ValueError('executed parent differs from the training freeze')
    registry_path = repo / 'config/perception_releases.json'
    registry = read(registry_path)
    parent = parent_version(registry, run['parent_perception_identity'])
    destination = repo / 'models/perception' / version
    if destination.exists() or version in registry['releases']:
        raise ValueError('preserve an existing model release')
    # Resume checkpoints contain an optimizer/RNG and are never inference releases.
    import torch
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if ('model_state_dict' not in state or any(k in state for k in ['optimizer', 'torch_rng', 'cuda_rng'])
            or not state['model_state_dict']
            or not all(isinstance(t, torch.Tensor) for t in state['model_state_dict'].values())):
        raise ValueError('checkpoint is not an inference-only tensor state')
    step = selected['step']
    exposure = checkpoint_exposure(selected['run'], step)
    summary = read(Path(selected['run']) / 'summary.json')
    pointer = repo / 'models/online/current.json'
    pointer_hash = sha256_file(pointer)
    destination.mkdir(parents=True)
    shutil.copyfile(checkpoint, destination / 'checkpoint.pt')
    if sha256_file(destination / 'checkpoint.pt') != identity['checkpoint_sha256']:
        raise ValueError('published neural bytes differ')
    spec = dict(schema_version='public-perception-release-1', version=version,
        architecture='TwinLiteNetPlus Medium', checkpoint='checkpoint.pt',
        perception_weights='model_state_dict', inference_only=True,
        perception_identity=identity, parent_version=parent,
        training_rows=run['new_rows'] + run['replay_rows'],
        training_rows_definition='Available unique manifest rows; actual selected-step exposure is separately counted.',
        selected_checkpoint_step=step, completed_source_execution_steps=run['steps'],
        available_new_rows=run['new_rows'], available_replay_rows=run['replay_rows'],
        unique_selected_checkpoint_rows_seen=exposure['unique_total_rows_seen'],
        unique_new_rows_seen=exposure['unique_new_rows_seen'],
        unique_replay_rows_seen=exposure['unique_replay_rows_seen'],
        optimizer_new_draws=exposure['selected_new_draws'],
        optimizer_replay_draws=exposure['selected_replay_draws'],
        training_selection_arm=run['arm'], training_seed=run['seed'],
        selection_arm_uses_GT_for_ranking=False,
        completed_source_training_elapsed_seconds=summary['elapsed_seconds'],
        selected_checkpoint_training_elapsed_seconds=summary.get('selected_checkpoint_active_seconds', summary['elapsed_seconds']),
        elapsed_seconds_definition='Recorded source elapsed time; scheduling pauses may be included. This is not a pure GPU-compute measurement.',
        training_bitwise_deterministic=run['strict_bitwise_determinism'],
        source_training_implementation_sha256=run['source_sha256'],
        source_protocol_sha256=run['protocol_sha256'],
        source_new_manifest_sha256=run['artifact_sha256']['new_manifest.jsonl'],
        source_exposure_selected_ID_sha256=exposure['unique_selected_ID_sha256'],
        original_adoption_decision_sha256=sha256_file(study / 'reports/perception_confirmation_v1.json'),
        checkpoint_storage='Exact selected inference snapshot bytes; no optimizer or full memberships.',
        scope='Sealed Dev choice passed equal-weather/hour same-map NN confirmation and legacy retention. Selection superiority, matched GP acceptance and native deployment are separate judgments.')
    save(destination / 'release.json', spec)
    registry['releases'][version] = dict(kind='adaptation', checkpoint_sha256=identity['checkpoint_sha256'],
        adaptation_run_sha256=identity['adaptation_run_sha256'], parent_version=parent,
        repository_model_release=str(destination.relative_to(repo)),
        repository_release_manifest_sha256=sha256_file(destination / 'release.json'),
        confirmation=dict(freeze_sha256=sha256_file(study / 'protocol/main_training_freeze_v1.json'),
            decision_sha256=sha256_file(study / 'reports/perception_confirmation_v1.json')),
        scope='Confirmed neural development release; online identity remains separately bound.')
    registry['active_development_version'] = version
    save(registry_path, registry)
    resolve_public_perception(destination, registry_path)
    if sha256_file(pointer) != pointer_hash:
        raise ValueError('neural-only publication must preserve the online pointer')
    save(output, dict(version='downstream-neural-publication-1', created_utc=datetime.now(timezone.utc).isoformat(),
        perception_version=version, parent_version=parent, perception_identity=identity,
        repository_model_release=str(destination.relative_to(repo)), online_pointer_unchanged=True,
        online_pointer_sha256=pointer_hash, source_sha256=sha256_file(Path(__file__)),
        choice_sha256=sha256_file(study / 'protocol/perception_Dev_choice_v1.json'),
        confirmation_sha256=sha256_file(study / 'reports/perception_confirmation_v1.json')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['study', 'repo', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--version', required=True)
    a = p.parse_args()
    publish(a.study, a.repo, a.version, a.output)


if __name__ == '__main__':
    main()
