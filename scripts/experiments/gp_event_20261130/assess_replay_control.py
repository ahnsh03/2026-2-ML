"""Assess a separately preregistered full-budget replay-only ablation.

The original primary and adoption rules remain frozen. This additional control
cannot be promoted using the already opened confirmation outcomes.
"""
from pathlib import Path
from datetime import datetime
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from common.bridge import sha256_file
from quality_estimation.perception_identity import identity_from_adaptation, load_adaptation
from scripts.experiments.gp_event_20261130.assess_neural import operational_evaluation, condition_bootstrap
from scripts.experiments.gp_event_20261130.choose_latest_perception import load, latest_metrics, retention_metrics


def read(path):
    return json.loads(Path(path).read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['plan', 'freeze', 'index', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve the ablation outcome')
    plan, freeze, index = map(read, [a.plan, a.freeze, a.index])
    root = a.index.parent.parent
    completed = read(root/'COLLECTION_COMPLETE.json')
    if (plan['source_primary_freeze_sha256'] != sha256_file(a.freeze)
            or plan['source_confirmation_plan_sha256'] != freeze['confirmation_plan_sha256']
            or plan['primary_adoption_can_change'] is not False
            or plan['registered_before_primary_outcomes'] is not True
            or datetime.fromisoformat(plan['registered_utc']) >= datetime.fromisoformat(completed['finished_utc'])
            or plan['analysis_implementation_sha256'] != sha256_file(Path(__file__))):
        raise ValueError('the secondary control was not fixed before outcome access')
    for relative, digest in freeze['implementation_sha256'].items():
        if sha256_file(Path(__file__).resolve().parents[3]/relative) != digest:
            raise ValueError('primary scientific implementation changed')
    ids = [r['sample_id'] for r in index['confirmation']['rows']]
    transform = freeze['gates']['neural']['primary_RGB_encoding']
    records, rowsets, packs = {}, {}, {}
    for name, item in plan['models'].items():
        identity = identity_from_adaptation(item['run'])
        _, run, _ = load_adaptation(item['run'])
        if item.get('perception_identity') is not None and identity != item['perception_identity']:
            raise ValueError('a predeclared existing control changed')
        if name == 'replay_only':
            if run['protocol_sha256'] != plan['replay_training_protocol_sha256']:
                raise ValueError('replay-only training changed after registration')
            if run['new_rows'] != 0 or run['replay_rows'] != 31121 or run['steps'] != 18000:
                raise ValueError('unmatched replay-only budget or original membership')
        score, rows, pack = operational_evaluation(item['pack'], identity, ids, transform)
        records[name] = dict(fresh_JPEG90=score, perception_identity=identity,
                             source_pack_sha256=sha256_file(Path(item['pack'])))
        rowsets[name], packs[name] = rows, pack
    reference = packs['replay_only']
    for name, pack in packs.items():
        if (pack['input_pixel_sha256'].tolist() != reference['input_pixel_sha256'].tolist()
                or not np.array_equal(pack['counts'][:, :, 0]+pack['counts'][:, :, 2],
                                      reference['counts'][:, :, 0]+reference['counts'][:, :, 2])):
            raise ValueError('encoding or GT differs across ablation arms: '+name)
    comparisons = {}
    before = records['replay_only']['fresh_JPEG90']
    for name, value in records.items():
        if name == 'replay_only':
            continue
        score = value['fresh_JPEG90']
        comparisons[name] = dict(
            new_bank_minus_replay_only_IoU=score['supported_road_macro_iou']-before['supported_road_macro_iou'],
            new_bank_minus_replay_only_near_error_rate=score['near_supported_error_rate']-before['near_supported_error_rate'],
            paired_condition_bootstrap=condition_bootstrap(rowsets['replay_only'], rowsets[name]),
            uses_GT_for_new_bank_ranking=name == 'GT_guided')
    replay_run = Path(plan['models']['replay_only']['run'])
    output = dict(version='full-budget-replay-ablation-1', models=records, comparisons=comparisons,
                  replay_only_latest_raw_development=latest_metrics(load(replay_run/'eval_latest')),
                  replay_only_original_retention=retention_metrics(load(replay_run/'eval_legacy')),
                  source_plan_sha256=sha256_file(a.plan), source_primary_freeze_sha256=sha256_file(a.freeze),
                  source_index_sha256=sha256_file(a.index), source_sha256=sha256_file(Path(__file__)),
                  primary_adoption_changed=False,
                  registration_scope=plan['registration_scope'],
                  scope='Same parent, objective, total steps/batch, seed and available original replay. '
                        'New-bank arms replace half the replay draws with new samples; replay-only uses all16 original draws. '
                        'One optimizer seed. GT-guided is an oracle intervention. This secondary control cannot select a new primary.')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(replay_only=before, contrasts=comparisons)), flush=True)


if __name__ == '__main__':
    main()
