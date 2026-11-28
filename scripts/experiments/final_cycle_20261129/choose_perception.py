"""Choose fixed-step RF/GP/random neural endpoints from Dev/retention only."""
from pathlib import Path
import argparse,json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.perception_identity import identity_from_adaptation
from quality_estimation.review_targets import support_aware_targets,review_target_definition_sha256
from quality_estimation.evidence_metrics import verify_paired_ids

def read(path):return json.loads(Path(path).read_text())
def load(directory):
 summary=read(directory/'summary.json')
 if(directory/'_SUCCESS').read_text().strip()!=sha256_file(directory/'summary.json'):raise ValueError('evaluation incomplete')
 rows=[json.loads(v)for v in(directory/'per_frame.jsonl').read_text().splitlines()]
 if len(rows)!=summary['rows']:raise ValueError('evaluation count differs')
 verify_paired_ids([r['sample_id']for r in rows],[r['sample_id']for r in rows])
 return summary,rows
def pooled(rows,head):
 counts=np.array([v['counts'][head]for v in rows],np.int64).sum(0)
 return float(counts[0]/counts.sum())if counts.sum()else None
def statistics(rows,roads):
 byroad={}
 for road in roads:
  selected=[r for r in rows if r['site']==road and r['counts']['lane'][0]+r['counts']['lane'][2]>=50]
  if not selected:raise ValueError('qualified Dev road lacks supported GT')
  byroad[road]=float(np.mean([r['counts']['lane'][0]/sum(r['counts']['lane'])for r in selected]))
 original=[r for r in rows if r['adaptation_role']=='retention']
 if not original:raise ValueError('missing original retention population')
 def near_event_rate(part):
  c=np.array([r['region_counts']for r in part if r['view']=='front'and'region_counts'in r],np.int64)
  return float(support_aware_targets(c)['near']['error'].mean())if len(c)else None
 return dict(new_by_road=byroad,new_road_macro=float(np.mean(list(byroad.values()))),
  original_pooled={h:pooled(original,h)for h in ['lane','drivable','white','yellow','stopline']},
  new_near_event_rate=near_event_rate([r for r in rows if r['site']in roads]),
  original_near_event_rate=near_event_rate(original),
  original_by_view={v:{h:pooled([r for r in original if r['view']==v],h)for h in ['lane','drivable']}for v in ['front','left','right']})
def judge(parent,candidate,design):
 gate=design['neural_dev_selection'];fail=[]
 gain=candidate['new_road_macro']-parent['new_road_macro']
 if gain<gate['minimum_new_dev_iou_gain']:fail.append('new_dev_minimum_iou_gain')
 delta={r:candidate['new_by_road'][r]-value for r,value in parent['new_by_road'].items()}
 if min(delta.values())< -gate['new_road_max_iou_drop']:fail.append('worst_new_road')
 for head,limit in [('lane',gate['old_retention_lane_iou_max_drop']),('drivable',gate['old_retention_drivable_iou_max_drop'])]+[(h,gate['old_retention_marking_class_max_drop'])for h in ['white','yellow','stopline']]:
  before=parent['original_pooled'][head];after=candidate['original_pooled'][head]
  if before is not None and(after is None or after<before-limit):fail.append('original_'+head)
 for view,heads in parent['original_by_view'].items():
  for head,before in heads.items():
   after=candidate['original_by_view'][view][head]
   if before is not None and(after is None or after<before-gate['old_retention_marking_class_max_drop']):fail.append('original_'+view+'_'+head)
 # The already specified near-event guard is also applied prospectively on Dev;
 # this cannot weaken confirmation acceptance or redefine event labels.
 limit=design['confirmation_gates']['supported_near_event_rate_max_increase']
 for field in ['new_near_event_rate','original_near_event_rate']:
  before=parent[field];after=candidate[field]
  if before is not None and(after is None or after>before+limit):fail.append(field)
 return dict(passes=not fail,failed_gates=fail,new_road_macro_gain=gain,road_deltas=delta)
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['study','parent-run','output']:p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args();s=a.study
 if a.output.exists():raise ValueError('preserve the neural Dev decision')
 design=read(s/'protocol/adoption_and_training_design.json');plan=read(s/'development/plan_frozen.json')
 roads=[r['route_id']for r in plan['routes']if r['expected_support_stratum']=='marked']
 bs,base=load(s/'perception_evaluations/parent_r2');parent=statistics(base,roads);records=[]
 for arm in design['nn_arms']:
  directory=s/'perception_evaluations'/arm;summary,rows=load(directory)
  if summary['manifest_sha256']!=bs['manifest_sha256']or summary['device']!=bs['device']or summary['precision']!=bs['precision']:raise ValueError('unmatched evaluation backend/population')
  verify_paired_ids([v['sample_id']for v in base],[v['sample_id']for v in rows])
  for left,right in zip(base,rows):
   for head in ['lane','drivable','white','yellow','stopline']:
    if sum(left['counts'][head][::2])!=sum(right['counts'][head][::2]):raise ValueError('GT support changed across models')
  m=statistics(rows,roads);run=s/'runs'/(arm+'_s291129');identity=identity_from_adaptation(run)
  if summary['perception_identity']!=identity:raise ValueError('evaluation/weights identity mismatch')
  records.append(dict(arm=arm,run=str(run),perception_identity=identity,metrics=m,
    **judge(parent,m,design),evaluation_summary_sha256=sha256_file(directory/'summary.json'),
    per_frame_sha256=sha256_file(directory/'per_frame.jsonl')))
 passing=[r for r in records if r['passes']]
 if passing:
  maximum=max(v['metrics']['new_road_macro']for v in passing)
  ties=[v for v in passing if v['metrics']['new_road_macro']>=maximum-.001]
  selected=min(ties,key=lambda v:(v['metrics']['new_near_event_rate'],design['nn_arms'].index(v['arm'])))
 else:selected=dict(arm='Retain_r2',run=str(a.parent_run),perception_identity=identity_from_adaptation(a.parent_run),metrics=parent)
 result=dict(version='final-cycle-neural-dev-choice-1',selected=selected,candidates=records,parent=parent,
  new_child_selected=bool(passing),same_parent_and_optimizer_budget=True,one_seed_per_arm=True,
  source_sha256=sha256_file(Path(__file__)),design_sha256=sha256_file(s/'protocol/adoption_and_training_design.json'),
  source_evaluation_manifest_sha256=bs['manifest_sha256'],review_target_definition_sha256=review_target_definition_sha256(),
  confirmation_accessed=False,scope='Development choice, not independent adoption. Only fixed-step raw endpoints are compared; no test winner substitution.')
 a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('NEURAL DEV CHOICE',selected['arm'],selected['perception_identity']['checkpoint_sha256'],flush=True)
if __name__=='__main__':main()
