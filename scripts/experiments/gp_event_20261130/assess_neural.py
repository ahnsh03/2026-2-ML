"""Paired fresh confirmation of the single latest-Dev neural choice."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import sys

import numpy as np

repo = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo))
from common.bridge import sha256_file
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.spatial_identity import validate_pack_perception
from scripts.experiments.gp_event_20261130.choose_latest_perception import load, paired, latest_metrics


def read(path):
    return json.loads(Path(path).read_text())


def operational_evaluation(path, identity, ids, transform):
    path=Path(path);receipt=read(path.with_suffix('.json'))
    validate_pack_perception(receipt,identity,'model_state_dict')
    if sha256_file(path)!=receipt['sha256']or receipt['rgb_input_transform']!=transform:
        raise ValueError('operational neural pack identity/encoding differs')
    with np.load(path)as z:data={k:z[k]for k in ['ids','site','weather','hour','counts','input_pixel_sha256']}
    if data['ids'].tolist()!=ids:raise ValueError('operational neural population differs')
    counts=data['counts'];whole=counts.sum(1);supported=(whole[:,0]+whole[:,2])>=50
    iou=whole[:,0]/np.maximum(whole.sum(1),1)
    roads={str(road):float(iou[supported&(data['site']==road)].mean())
           for road in np.unique(data['site'])if(supported&(data['site']==road)).any()}
    if not roads:raise ValueError('operational neural pack lacks supported GT')
    metrics=dict(supported_road_macro_iou=float(np.mean(list(roads.values()))),supported_by_road=roads,
        near_supported_error_rate=float(support_aware_targets(counts)['near']['error'].mean()),rows=len(ids))
    rows=[dict(sample_id=ids[i],site=str(data['site'][i]),weather=int(data['weather'][i]),hour=int(data['hour'][i]),
        counts=dict(lane=whole[i].tolist()),region_counts=counts[i].tolist())for i in range(len(ids))]
    return metrics,rows,data


def condition_bootstrap(parent_rows, selected_rows, seed=301130, draws=2000):
    rng = np.random.default_rng(seed)
    blocks = {}
    for road in sorted({r['site'] for r in parent_rows}):
        values = {}
        for left, right in zip(parent_rows, selected_rows):
            if left['site'] != road:
                continue
            tp, fp, fn = left['counts']['lane']
            if tp + fn < 50:
                continue
            key = (left['weather'], left['hour'])
            record = values.setdefault(key, [0., 0., 0])
            record[0] += tp / (tp + fp + fn)
            a, b, c = right['counts']['lane']
            record[1] += a / (a + b + c)
            record[2] += 1
        if not values:
            continue
        blocks[road] = np.asarray(list(values.values()), float)
    if not blocks:raise ValueError('no supported road for the paired bootstrap')
    gains = []
    for _ in range(draws):
        roads = []
        for values in blocks.values():
            take = values[rng.integers(0, len(values), len(values))]
            total = take.sum(0)
            roads.append((total[1] - total[0]) / total[2])
        gains.append(np.mean(roads))
    return dict(draws=draws, seed=seed, interval95=np.quantile(gains, [.025,.975]).tolist(),
        included_roads=sorted(blocks),
        scope='Paired weather/hour-block bootstrap within fixed supported roads; unsupported planned roads fail a separate support gate. Not a confidence interval over new cities or training seeds.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['freeze', 'evaluations', 'source-index', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve the fresh neural result')
    freeze = read(a.freeze)
    root = a.source_index.parent.parent
    before = list(root.glob('*_before.json'))
    if (read(root/'COLLECTION_COMPLETE.json')['plan_sha256'] != freeze['confirmation_plan_sha256']
            or not before or any(datetime.fromisoformat(read(p)['utc']) < datetime.fromisoformat(freeze['frozen_utc']) for p in before)):
        raise ValueError('fresh capture plan/time does not match the prospective freeze')
    inputs = read(a.evaluations)
    parent, selected = load(Path(inputs['parent_r2'])), load(Path(inputs['selected']))
    paired(parent, selected)
    ids = [r['sample_id'] for r in read(a.source_index)['confirmation']['rows']]
    if [r['sample_id'] for r in parent[1]] != ids:
        raise ValueError('neural evaluation membership differs from the frozen RGB selection')
    for name, result in [('parent_r2', parent), ('selected', selected)]:
        if result[0]['perception_identity'] != freeze['perception_models'][name]['perception_identity']:
            raise ValueError('fresh inference changed a frozen neural checkpoint')
    raw_bm,raw_cm=latest_metrics(parent),latest_metrics(selected)
    by_name={v['name']:v for v in freeze['review_candidates']}
    transform=freeze['gates']['neural']['primary_RGB_encoding']
    bm,base_rows,base_pack=operational_evaluation(by_name['parent_GP']['pack'],freeze['perception_models']['parent_r2']['perception_identity'],ids,transform)
    cm,selected_rows,selected_pack=operational_evaluation(by_name['selected_GP']['pack'],freeze['perception_models']['selected']['perception_identity'],ids,transform)
    if(not np.array_equal(base_pack['counts'][:,:,0]+base_pack['counts'][:,:,2],selected_pack['counts'][:,:,0]+selected_pack['counts'][:,:,2])
            or base_pack['input_pixel_sha256'].tolist()!=selected_pack['input_pixel_sha256'].tolist()):
        raise ValueError('operational paired GT or encoded RGB differs')
    gate = freeze['gates']['neural']
    delta = {road: cm['supported_by_road'][road] - value for road, value in bm['supported_by_road'].items()}
    planned_roads=sorted({r['site']for r in read(a.source_index)['confirmation']['rows']})
    nonworse = sum(v >= 0 for v in delta.values()) / len(planned_roads)
    gain = cm['supported_road_macro_iou'] - bm['supported_road_macro_iou']
    support = {road: sum(r['site']==road and r['counts']['lane'][0]+r['counts']['lane'][2]>=gate['minimum_whole_quality_GT_pixels']
                        for r in base_rows) for road in planned_roads}
    failures = []
    if gain < gate['minimum_supported_road_macro_iou_gain']:
        failures.append('fresh_minimum_road_macro_iou_gain')
    if nonworse < gate['minimum_nonworse_supported_road_fraction']:
        failures.append('fresh_nonworse_road_fraction')
    if min(delta.values()) < -gate['maximum_any_supported_road_iou_drop']:
        failures.append('fresh_worst_road_loss')
    if cm['near_supported_error_rate'] > bm['near_supported_error_rate'] + gate['maximum_near_supported_event_rate_increase']:
        failures.append('fresh_near_supported_error_increase')
    if any(value < gate['minimum_whole_quality_supported_rows_per_road'] for value in support.values()):
        failures.append('fresh_supported_quality_rows_per_road')
    if freeze['perception_models']['selected']['perception_identity'] == freeze['perception_models']['parent_r2']['perception_identity']:
        failures.append('no_new_neural_checkpoint')
    controls={};control_rows={}
    for item in freeze.get('neural_controls',[]):
        name=item['name'];raw=load(Path(inputs[name]));paired(parent,raw)
        if raw[0]['perception_identity']!=item['perception_identity']:
            raise ValueError('a neural diagnostic control changed checkpoint')
        metrics,rows,pack=operational_evaluation(item['pack'],item['perception_identity'],ids,transform)
        if(not np.array_equal(base_pack['counts'][:,:,0]+base_pack['counts'][:,:,2],pack['counts'][:,:,0]+pack['counts'][:,:,2])
                or base_pack['input_pixel_sha256'].tolist()!=pack['input_pixel_sha256'].tolist()):
            raise ValueError('control GT or camera input differs')
        controls[name]=dict(metrics=metrics,raw_secondary=latest_metrics(raw),selection_arm=item['selection_arm'],
            step=item['step'],perception_identity=item['perception_identity'],diagnostic_only=True)
        control_rows[name]=rows
    comparisons={}
    for step in sorted({v['step']for v in controls.values()}):
        gp='GP3072_step'+str(step);random='Random3072_step'+str(step)
        if gp not in controls or random not in controls:raise ValueError('unpaired GP/random neural control')
        g=controls[gp]['metrics'];r=controls[random]['metrics']
        comparisons[str(step)]=dict(GP_minus_random_road_macro_iou=g['supported_road_macro_iou']-r['supported_road_macro_iou'],
            GP_minus_random_near_error_rate=g['near_supported_error_rate']-r['near_supported_error_rate'],
            paired_condition_bootstrap=condition_bootstrap(control_rows[random],control_rows[gp]),
            interpretation='Same parent, objective, seed, optimizer budget, replay and condition counts. One selection draw and one training seed; this does not choose a new primary.')
    result = dict(version='gp-event-neural-confirmation-1', passes=not failures, failed_gates=failures,
        parent=bm, selected=cm, road_macro_iou_gain=gain, by_road_iou_gain=delta,
        nonworse_road_fraction=nonworse, supported_rows_by_road=support,
        near_supported_error_rate_delta=cm['near_supported_error_rate']-bm['near_supported_error_rate'],
        paired_condition_bootstrap=condition_bootstrap(base_rows,selected_rows),
        primary_RGB_encoding=transform,
        uncompressed_cached_secondary=dict(parent=raw_bm,selected=raw_cm,
            scope='Secondary raw PNG evaluation; primary fresh gates use the fixed JPEG90 online approximation.'),
        neural_diagnostic_controls=controls,GP_vs_random_matched_neural_comparisons=comparisons,
        operational_parent_pack_sha256=sha256_file(Path(by_name['parent_GP']['pack'])),
        operational_selected_pack_sha256=sha256_file(Path(by_name['selected_GP']['pack'])),
        source_freeze_sha256=sha256_file(a.freeze), source_index_sha256=sha256_file(a.source_index),
        parent_evaluation_sha256=sha256_file(Path(inputs['parent_r2'])/'summary.json'),
        selected_evaluation_sha256=sha256_file(Path(inputs['selected'])/'summary.json'),
        source_sha256=sha256_file(Path(__file__)), no_post_confirmation_winner_substitution=True,
        scope='Fresh same-map neural confirmation. Full original retention was checked during Dev selection. Perception improvement and GP review acceptance are separate results.')
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('FRESH NEURAL', gain, result['passes'], failures, flush=True)


if __name__ == '__main__':
    main()
