"""Seal completed observer outputs and detect later edits to their evidence."""
from pathlib import Path
import json
from common.bridge import sha256_file

REQUIRED=('context.json','predictions.jsonl','processed_rgb.jsonl','candidates.jsonl',
          'inference_skipped.jsonl','features.npz')
ALLOWED=(*REQUIRED,'triggers.jsonl')


def output_hashes(directory):
    directory=Path(directory)
    return {name:sha256_file(directory/name)for name in ALLOWED if(directory/name).exists()}


def verify_outputs(directory,require_sealed=False):
    directory=Path(directory);run_path=directory/'run.json';success=directory/'_SUCCESS'
    if not run_path.exists()or not success.exists():raise ValueError('observer output is not complete')
    run=json.loads(run_path.read_text())
    if run.get('status')!='complete'or success.read_text().strip()!=sha256_file(run_path):
        raise ValueError('observer completion receipt changed')
    hashes=run.get('artifact_sha256')
    if hashes is None:
        if require_sealed:raise ValueError('legacy observer output has no sealed artifact inventory')
        return False
    if not set(REQUIRED)<=set(hashes)or not set(hashes)<=set(ALLOWED):
        raise ValueError('observer artifact inventory differs')
    for name,digest in hashes.items():
        path=directory/name
        if not path.is_file()or sha256_file(path)!=digest:
            raise ValueError('observer artifact changed: '+name)
    return True
