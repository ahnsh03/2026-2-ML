"""Audit actual cycling draws and complete source-role exclusion, without GT."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import numpy as np

from common.bridge import sha256_file
from quality_estimation.retrain_streaming import BalancedBatches


def read(path):return json.loads(Path(path).read_text())
def lines(path):return [json.loads(line)for line in Path(path).read_text().splitlines()if line.strip()]


def unique(rows):
    ids={row['sample_id']for row in rows};pixels={row['pixel_sha256']for row in rows}
    if len(ids)!=len(rows)or len(pixels)!=len(rows):raise ValueError('duplicate source IDs/pixels within a role')
    return ids,pixels


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();s=a.study
    if a.output.exists():raise ValueError('preserve an existing draw/role audit')
    protocol=read(s/'protocol/training_matched.json');selection=read(s/'bank_selection/selection.json')
    replay=lines(s/'protocol/full_r2_replay_cached.jsonl');replay_ids,replay_pixels=unique(replay)
    original=[row for row in replay if row.get('source_role')=='f0_train']
    if len(original)!=protocol['original_replay_rows']:raise ValueError('the full original replay pool is not preserved')
    quality=read(s/'protocol/quality_fit2500_mixed_index.json')['quality_fit']['rows']
    quality_ids,quality_pixels=unique(quality)
    if quality_ids&replay_ids or quality_pixels&replay_pixels:
        raise ValueError('quality fitting overlaps existing perception training')
    reservation=read(s/'protocol/quality_fit_reservation_frozen.json')
    if len(quality)!=2500 or reservation['new_rows']!=1152:raise ValueError('quality fitting reservation changed')
    role_summary={};evaluation=[]
    for role in ['development','calibration','confirmation']:
        path=s/role/'registry/index_all.json'
        if not path.exists():
            if role=='confirmation':continue
            raise ValueError('complete source role is missing')
        rows=read(path)[role]['rows'];unique(rows);evaluation.extend(rows)
        role_summary[role]=dict(all_collected_rows=len(rows),index_sha256=sha256_file(path))
    evaluation_ids,evaluation_pixels=unique(evaluation)
    if quality_ids&evaluation_ids or quality_pixels&evaluation_pixels:raise ValueError('quality fitting/evaluation overlap')
    results={};reference_replay=None
    for arm in protocol['selection_arms']:
        new=lines(s/'protocol'/(arm+'_cached.jsonl'));new_ids,new_pixels=unique(new)
        if len(new)!=3072 or len(replay)!=31121:raise ValueError('unmatched bank sizes')
        if(new_ids&replay_ids or new_pixels&replay_pixels or new_ids&quality_ids or new_pixels&quality_pixels
           or(new_ids|replay_ids)&evaluation_ids or(new_pixels|replay_pixels)&evaluation_pixels):
            raise ValueError('training and quality/evaluation roles overlap')
        counts=np.zeros(len(new)+len(replay),np.int64);replay_digest=hashlib.sha256()
        for batch in BalancedBatches(len(new),len(replay),protocol['new_per_batch'],protocol['replay_per_batch'],
                protocol['steps'],protocol['seed']):
            np.add.at(counts,batch,1)
            replay_digest.update(np.asarray(batch[protocol['new_per_batch']:],dtype='<i8').tobytes())
        digest=replay_digest.hexdigest()
        if reference_replay is not None and reference_replay!=digest:raise ValueError('replay sequence differs between arms')
        reference_replay=digest
        if counts.min()==0:raise ValueError('the declared complete training pools are not covered')
        replay_draws=counts[len(new):]
        distributions={}
        for field in ['view','source_role']:
            keys=sorted({str(row.get(field,'unknown'))for row in replay})
            distributions[field]={key:dict(pool_rows=sum(str(row.get(field,'unknown'))==key for row in replay),
                draws=int(sum(int(draw)for row,draw in zip(replay,replay_draws)if str(row.get(field,'unknown'))==key)))for key in keys}
        admission=lines(s/'bank_selection'/(arm+'_rgb_admissions.jsonl'))
        quotas=Counter((row['group'],row['weather'],row['hour'])for row in admission)
        if len(quotas)!=192 or set(quotas.values())!={16}:raise ValueError('environment quotas differ')
        results[arm]=dict(new_rows=len(new),replay_rows=len(replay),
            new_draws=int(counts[:len(new)].sum()),replay_draws=int(counts[len(new):].sum()),
            new_visits_histogram={str(k):v for k,v in Counter(counts[:len(new)].tolist()).items()},
            replay_visits_histogram={str(k):v for k,v in Counter(counts[len(new):].tolist()).items()},
            identical_replay_sequence_sha256=digest,conditions=len(quotas),quota_per_condition=16,
            replay_distributions=distributions,
            bank_sha256=sha256_file(s/'protocol'/(arm+'_cached.jsonl')),
            GT_used_in_draw_audit=False)
    report=dict(version='final-cycle-training-roles-audit-1',passes=True,arms=results,
        quality_fit_rows=len(quality),new_quality_reservations=reservation['new_rows'],evaluation_roles=role_summary,
        selector_source_sha256=selection['source_sha256'],protocol_sha256=sha256_file(s/'protocol/training_matched.json'),
        replay_manifest_sha256=sha256_file(s/'protocol/full_r2_replay_cached.jsonl'),
        sampler_source_sha256=sha256_file(Path(__file__).resolve().parents[3]/'src/quality_estimation/retrain_streaming.py'),
        source_sha256=sha256_file(Path(__file__)),
        source_frame_overlap_checked=True,all_collected_evaluation_rows_checked=True,
        quality_fit_excluded_from_all_perception_training=True,
        original_replay_by_view=dict(Counter(row.get('view','unknown')for row in original)),
        original_rows_with_direct_weather_hour_tags=sum(row.get('weather')is not None and row.get('hour')is not None for row in original),
        original_environment_balance_scope='All original source members remain present and receive cycling visits. Original replay rows without direct weather/hour tags are not assigned inferred metadata or claimed to be exactly environment-balanced.',
        scope='Exact source-ID/pixel exclusions and actual sampler coverage. Does not establish geographic/FOV independence from original perception training or independent training seeds.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('TRAINING DRAW AND ROLE AUDIT',report['passes'],list(role_summary),flush=True)


if __name__=='__main__':main()
