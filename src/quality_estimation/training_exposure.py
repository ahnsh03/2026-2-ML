"""Reconstruct selected-checkpoint exposure from the sealed cycling sampler.

Available membership and optimizer draws are distinct. The exact sampler class
is read from the recorded training source; logged batches verify the replay.
No checkpoint tensors or training source files are modified.
"""
from pathlib import Path
import ast
import hashlib
import json

import numpy as np

from .perception_identity import load_adaptation


def checkpoint_exposure(directory, step):
    root = Path(directory)
    _, run, _ = load_adaptation(root)
    if type(step) is not int or not 1 <= step <= run['steps']:
        raise ValueError('selected step is outside the executed run')
    protocol = json.loads((root / 'protocol.json').read_text())
    rows = {}
    for name in ['new', 'replay']:
        rows[name] = [json.loads(line) for line in (root / (name + '_manifest.jsonl')).read_text().splitlines() if line.strip()]
    source = root / 'source/retrain_streaming.py'
    if 'source/retrain_streaming.py' not in run['artifact_sha256']:
        raise ValueError('the sampler source is not part of the sealed run inventory')
    tree = ast.parse(source.read_text())
    sampler = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'BalancedBatches')
    namespace = dict(np=np, Sampler=object)
    # Execute only this verified, repository-owned sampler class, not imports or main.
    exec(compile(ast.Module(body=[sampler], type_ignores=[]), str(source), 'exec'), namespace)
    batches = namespace['BalancedBatches'](len(rows['new']), len(rows['replay']),
        protocol['new_per_batch'], protocol['replay_per_batch'], run['steps'], protocol['seed'])
    logged = {row['step']: row for row in
              (json.loads(line) for line in (root / 'training_steps.jsonl').read_text().splitlines())
              if row['step'] <= step}
    all_rows = rows['new'] + rows['replay']
    new_seen, replay_seen = set(), set()
    checked = 0
    for number, batch in enumerate(batches, 1):
        if number > step:
            break
        ids = [all_rows[i]['sample_id'] for i in batch]
        if number in logged:
            if ids != logged[number]['sample_ids']:
                raise ValueError('sampler replay disagrees with the actual logged optimizer batch')
            checked += 1
        for i in batch:
            (new_seen if i < len(rows['new']) else replay_seen).add(all_rows[i]['sample_id'])
    if not checked:
        raise ValueError('no logged batch supports this exposure reconstruction')
    return dict(selected_checkpoint_step=step, completed_source_execution_steps=run['steps'],
        available_new_rows=len(rows['new']), available_replay_rows=len(rows['replay']),
        selected_new_draws=step * protocol['new_per_batch'],
        selected_replay_draws=step * protocol['replay_per_batch'],
        unique_new_rows_seen=len(new_seen), unique_replay_rows_seen=len(replay_seen),
        unique_total_rows_seen=len(new_seen | replay_seen), verified_logged_optimizer_batches=checked,
        unique_selected_ID_sha256=hashlib.sha256('\n'.join(sorted(new_seen | replay_seen)).encode()).hexdigest(),
        sampler_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        scope='Exact deterministic sampler replay checked against logged optimizer batches. Membership lists all available data; this counts only draws before the selected checkpoint. Original knowledge in parent weights is separate.')
