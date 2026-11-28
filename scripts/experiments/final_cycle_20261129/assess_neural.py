"""Evaluate only the frozen neural choice and fixed matched controls."""
from pathlib import Path
from datetime import datetime
import argparse,json,sys
import numpy as np
from common.bridge import sha256_file
from quality_estimation.evidence_metrics import verify_paired_ids
try:from .choose_perception import load
except ImportError:from choose_perception import load
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scene_cycle_20261128'))
from assess_perception_confirmation import validate_source_membership,supported_metrics,condition_bootstrap


def read(path):return json.loads(Path(path).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['freeze','evaluations','source-index','output']:p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve independent neural results')
    freeze=read(a.freeze);index=read(a.source_index)['confirmation']['rows'];root=a.source_index.parent.parent
    if read(root/'COLLECTION_COMPLETE.json')['plan_sha256']!=freeze['confirmation_plan_sha256']:
        raise ValueError('confirmation collection plan changed')
    before=list(root.glob('*_before.json'))
    if not before or any(datetime.fromisoformat(read(f)['utc'])<datetime.fromisoformat(freeze['frozen_utc'])for f in before):
        raise ValueError('neural confirmation preceded the freeze')
    sources=read(a.evaluations);loaded={};summaries={};reference=None
    for name,path in sources.items():
        summary,rows=load(Path(path));expected=freeze['perception_models'][name]['perception_identity']
        if(summary['perception_identity']!=expected or not summary['device'].startswith('cuda')or not summary.get('gpu')):
            raise ValueError('wrong perception identity or non-CUDA evaluation')
        validate_source_membership(rows,index)
        if reference is None:reference=(summary,rows)
        else:
            if summary['manifest_sha256']!=reference[0]['manifest_sha256']or summary['precision']!=reference[0]['precision']:
                raise ValueError('unpaired evaluation inputs/backend')
            verify_paired_ids([v['sample_id']for v in reference[1]],[v['sample_id']for v in rows])
            for left,right in zip(reference[1],rows):
                if left['pixel_sha256']!=right['pixel_sha256']:raise ValueError('RGB pixels changed')
                for head in ['lane','drivable','white','yellow','stopline']:
                    if sum(left['counts'][head][::2])!=sum(right['counts'][head][::2]):raise ValueError('GT support changed')
                lc=np.asarray(left['region_counts']);rc=np.asarray(right['region_counts'])
                if not np.array_equal(lc[:,0]+lc[:,2],rc[:,0]+rc[:,2]):raise ValueError('band GT support changed')
        loaded[name]=rows;summaries[name]=summary
    required=set(freeze['perception_models'])
    if set(loaded)!=required:raise ValueError('frozen neural models are missing or unexpected')
    marked=freeze['marked_confirmation_sites'];scores={name:supported_metrics(rows,marked)for name,rows in loaded.items()}
    parent=scores['parent_r2'];selected=scores['selected'];gate=freeze['gates']['neural'];failed=[]
    unchanged=freeze['perception_models']['selected']['perception_identity']==freeze['perception_models']['parent_r2']['perception_identity']
    gain=selected['marked_macro']-parent['marked_macro']
    delta={road:selected['marked_by_segment'][road]-value for road,value in parent['marked_by_segment'].items()}
    if not unchanged:
        if gain<gate['minimum_new_link_macro_iou_gain']:failed.append('minimum_independent_iou_gain')
        if np.mean(np.asarray(list(delta.values()))>=-1e-12)<gate['minimum_nonworse_link_fraction']:failed.append('nonworse_link_fraction')
        if min(delta.values())< -gate['maximum_any_new_link_iou_drop']:failed.append('worst_link')
        before=parent['image_band_errors']['near']['supported_error_frame_rate'];after=selected['image_band_errors']['near']['supported_error_frame_rate']
        if after>before+gate['supported_near_event_rate_max_increase']:failed.append('near_supported_error_rate')
    matched={}
    for left,right in [('RF3072','Random3072'),('GP3072','Random3072'),('GP3072','RF3072')]:
        matched[left+'__'+right]=dict(marked_macro_delta=scores[left]['marked_macro']-scores[right]['marked_macro'],
            paired_condition_bootstrap=condition_bootstrap(loaded[left],loaded[right],marked))
    result=dict(version='final-cycle-neural-confirmation-1',scores=scores,marked_macro_gain=gain,marked_link_deltas=delta,
        selected_is_existing_parent=unchanged,new_child_passes=not unchanged and not failed,failed_gates=failed,
        paired_condition_bootstrap=condition_bootstrap(loaded['selected'],loaded['parent_r2'],marked),
        matched_selection_effect=matched,one_training_seed_per_arm=True,controls_cannot_replace_primary=True,
        source_freeze_sha256=sha256_file(a.freeze),source_index_sha256=sha256_file(a.source_index),
        evaluation_summary_sha256={name:sha256_file(Path(path)/'summary.json')for name,path in sources.items()},
        per_frame_sha256={name:sha256_file(Path(path)/'per_frame.jsonl')for name,path in sources.items()},
        gpu={name:summary['gpu']for name,summary in summaries.items()},source_sha256=sha256_file(Path(__file__)),
        no_post_confirmation_retuning=True,automatic_adoption_performed=False,
        scope='Fixed new same-map links and weather/hour blocks. Conditional bootstrap intervals do not establish new-city or repeated-training generalization. Original retention was separately checked before this capture.')
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('NEURAL INDEPENDENT RESULT',gain,failed,'retained parent',unchanged,flush=True)


if __name__=='__main__':main()
