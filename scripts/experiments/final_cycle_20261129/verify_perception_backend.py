"""Verify the preselected neural endpoint on actual CUDA before confirmation.

A rejected endpoint falls back to its parent. This never chooses another arm
using the CUDA results or opens independent confirmation data.
"""
from pathlib import Path
import argparse,json
from common.bridge import sha256_file
try:from .choose_perception import load,statistics,judge
except ImportError:from choose_perception import load,statistics,judge


def read(path):return json.loads(Path(path).read_text())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['study','choice','parent-evaluation','selected-evaluation','output']:
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve the backend verification')
    choice=read(a.choice);selected=choice['selected'];s=a.study
    design=read(s/'protocol/adoption_and_training_design.json')
    plan=read(s/'development/plan_frozen.json')
    roads=[r['route_id']for r in plan['routes']if r['expected_support_stratum']=='marked']
    ps,parent=load(a.parent_evaluation);cs,child=load(a.selected_evaluation)
    for summary in [ps,cs]:
        if not summary['device'].startswith('cuda') or summary.get('gpu')is None:
            raise ValueError('actual CUDA evaluation required')
    if ps['manifest_sha256']!=cs['manifest_sha256']or ps['precision']!=cs['precision']:
        raise ValueError('paired backend or population differs')
    if cs['perception_identity']!=selected['perception_identity']:
        raise ValueError('CUDA evaluated another selected model')
    for left,right in zip(parent,child):
        if left['sample_id']!=right['sample_id']or left['pixel_sha256']!=right['pixel_sha256']:
            raise ValueError('CUDA input membership differs')
        for head in ['lane','drivable','white','yellow','stopline']:
            if sum(left['counts'][head][::2])!=sum(right['counts'][head][::2]):
                raise ValueError('CUDA GT support differs')
    if len(parent)!=len(child):raise ValueError('CUDA population length differs')
    parent_metrics=statistics(parent,roads);child_metrics=statistics(child,roads)
    unchanged=ps['perception_identity']==cs['perception_identity']
    gates=dict(passes=True,failed_gates=[],reason='Existing parent, no neural update')if unchanged else judge(parent_metrics,child_metrics,design)
    retained=dict(arm='Retain_r2',run=read(s/'reports/perception_evaluations_complete.json')['records'][0]['run'],
                  perception_identity=ps['perception_identity'],metrics=parent_metrics)
    result=dict(version='paired-cuda-preconfirmation-check-1',status='verified',
        selected=selected if gates['passes']else retained,gates=gates,
        proposed_choice_sha256=sha256_file(a.choice),proposed_endpoint_rejected=not gates['passes'],
        parent_metrics=parent_metrics,proposed_metrics=child_metrics,
        parent_evaluation_sha256=sha256_file(a.parent_evaluation/'summary.json'),
        selected_evaluation_sha256=sha256_file(a.selected_evaluation/'summary.json'),
        parent_gpu=ps.get('gpu'),selected_gpu=cs.get('gpu'),
        source_sha256=sha256_file(Path(__file__)),confirmation_accessed=False,
        scope='Same frozen Dev/original-retention rows on actual CUDA. Only the CPU-selected endpoint is checked; rejection retains the parent, never another arm.')
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('CUDA CHECK',result['selected']['arm'],gates,flush=True)


if __name__=='__main__':main()
