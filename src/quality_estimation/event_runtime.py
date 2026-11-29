"""Additional GP/exploration checks without changing historical runtime replay."""
from pathlib import Path
import json

from common.bridge import sha256_file
from .runtime_catalog import online_runtime


def event_runtime(manifest, repo_root=None):
    root = (Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]).resolve()
    spec, paths = online_runtime(manifest, root)
    relative = spec.get('exploration_policy')
    if not relative or not spec.get('exploration_policy_sha256'):
        raise ValueError('event-only GP launch requires a pinned exploration policy')
    audit_path = (root / relative).resolve()
    audit_path.relative_to(root)
    if sha256_file(audit_path) != spec['exploration_policy_sha256']:
        raise ValueError('exploration policy changed after publication')
    audit = json.loads(audit_path.read_text())
    recording = json.loads(paths['event_policy'].read_text())
    bundle = json.loads((paths['review_root'] / 'primary/bundle_manifest.json').read_text())
    if bundle['quality_kind'] != 'GP' or bundle['error_kind'] != 'GP':
        raise ValueError('the manual-wheel event runtime requires GP quality and GP review')
    if (audit.get('version') != 'GP-label-acquisition-policy-1'
            or audit.get('bundle_manifest_sha256') != spec['bundle_manifest_sha256']
            or audit.get('perception_checkpoint_sha256') != spec['perception_identity']['checkpoint_sha256']
            or audit.get('uses_online_ground_truth') is not False
            or audit.get('GT_labels_observed_online') is not False
            or audit.get('declares_perception_failure') is not False
            or audit.get('automatic_training_admission') is not False
            or recording.get('continuous_failure_recording') is not True):
        raise ValueError('event runtime changed model identity or GT-free recording semantics')
    paths['exploration_policy'] = audit_path
    return spec, paths
