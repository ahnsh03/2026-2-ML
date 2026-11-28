"""Deterministic Dev selection with the actual online window/budget rule.

Cal supplies residuals/reference levels. Dev supplies comparisons only. This
script never accepts independent confirmation rows, deploys models, or trains
the perception network. Timing is recorded, never used to break a result tie.
"""
from pathlib import Path
import argparse,json,sys,time,math
import numpy as np
from common.bridge import sha256_file
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.spatial_identity import validate_pack_perception
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.portable_forest import PortableForest
from quality_estimation.scene_environment import SceneEnvironment,PHOTO_COLUMNS
from quality_estimation.review_targets import support_aware_targets,gaussian_utility
from quality_estimation.support_review_selection import select_supported_review
from quality_estimation.environment_selection import fit_environment_reference,thresholds,calibrated_priority
from quality_estimation.evidence_metrics import quality_summary,binary_review_summary

def read(p):return json.loads(Path(p).read_text())
def save(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def pack(path,identity):
 receipt=read(path.with_suffix('.json'));validate_pack_perception(receipt,identity,'model_state_dict')
 if sha256_file(path)!=receipt['sha256']:raise ValueError('pack changed')
 with np.load(path)as z:return{k:z[k]for k in z.files}
def environment_vectors(data,path,schema,model):
 with np.load(path)as z:
  if z['ids'].tolist()!=data['ids'].tolist()or z['columns'].tolist()!=model.hist_columns:raise ValueError('environment descriptors differ')
  if 'input_pixel_sha256'in data:
   if 'input_pixel_sha256'not in z.files or z['input_pixel_sha256'].tolist()!=data['input_pixel_sha256'].tolist():raise ValueError('RGB/environment encoding pixels differ')
  hist=z['X'].copy()
 return np.c_[hist,data['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]]]
def metrics(selected,data,target):
 mask=np.zeros(len(data['ids']),bool);mask[selected]=True
 def recall(value,where=None):
  where=np.ones(len(mask),bool)if where is None else where
  den=float(value[where].sum());return float(value[where&mask].sum()/den)if den else None
 byroad={}
 for road in np.unique(data['site']):
  part=data['site']==road
  byroad[str(road)]=dict(utility=recall(target['review_utility'],part),near=recall(target['near']['error'].astype(float),part))
 available=[r['utility']for r in byroad.values()if r['utility']is not None]
 near=[r['near']for r in byroad.values()if r['near']is not None]
 review=binary_review_summary(target['near']['error'],mask)
 return dict(utility_road_macro=float(np.mean(available))if available else None,
  utility_recall=recall(target['review_utility']),near_error_road_macro=float(np.mean(near))if near else None,
  near_fn_recall=recall(target['near']['false_negative'].astype(float)),
  near_fp_recall=recall(target['near']['false_positive'].astype(float)),
  selected_no_supported_error_fraction=float(np.mean(target['review_utility'][selected]==0))if len(selected)else None,
  near_review=review,by_road=byroad,
  by_hour={str(h):dict(rows=int((data['hour']==h).sum()),selected=int((mask&(data['hour']==h)).sum()),near_recall=recall(target['near']['error'].astype(float),data['hour']==h))for h in np.unique(data['hour'])})

def choose(candidates,records,rules):
 globals_=[r for r in candidates if r['policy']['mode']=='supported_utility'and r['policy']['grouping']=='global'
  and r['policy']['balanced_floor']==0 and r['policy']['beta']==0 and r['policy']['information_fraction']==0]
 if not globals_:raise ValueError('no frozen global utility control')
 if any(r['metrics']['utility_road_macro']is None for r in globals_):raise ValueError('no supported Dev errors; policy selection is not justified')
 baseline=max(globals_,key=lambda r:(r['metrics']['utility_road_macro'],r['metrics']['near_error_road_macro']or 0.,r['tag']))
 eligible=[]
 for r in candidates:
  p=r['policy'];complexity=p['mode']!='supported_utility'or p['grouping']!='global'or p['balanced_floor']>0 or p['beta']!=0 or p['information_fraction']>0
  reasons=[]
  if complexity:
   if r['metrics']['utility_road_macro']<baseline['metrics']['utility_road_macro']+rules['minimum_complex_policy_utility_gain']:reasons.append('minimum_utility_gain')
   differences=[]
   for road,ref in baseline['metrics']['by_road'].items():
    value=r['metrics']['by_road'][road]['utility']
    if ref['utility']is not None and value is not None:differences.append(value-ref['utility'])
   if len(differences)<2 or np.mean(np.array(differences)>=-1e-12)<rules['minimum_nonworse_road_fraction']:reasons.append('road_consistency')
  b=baseline['metrics']['near_error_road_macro'];v=r['metrics']['near_error_road_macro']
  if b is not None and(v is None or v<b-rules['near_recall_max_loss']):reasons.append('near_recall_guard')
  r['eligibility_failures']=reasons
  if not reasons:eligible.append(r)
 best=max(r['metrics']['utility_road_macro']for r in eligible)
 near=[r for r in eligible if r['metrics']['utility_road_macro']>=best-rules['review_utility_tie']]
 def key(r):
  p=r['policy'];record=records[r['tag']]
  return(p['mode']!='supported_utility',p['grouping']!='global',p['information_fraction'],abs(p['beta']),p['balanced_floor'],
   record['kind']!='GP',len(record['columns']),-r['metrics']['utility_road_macro'],r['tag'],p['grouping'],p['information_mode'])
 return min(near,key=key),baseline

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['models','schema','dev-pack','cal-pack','dev-environment','cal-environment','environment-bundle','rules','output']:
  p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args()
 if a.output.exists():raise ValueError('preserve the frozen Dev selection')
 a.output.mkdir(parents=True)
 fit=read(a.models/'fit_complete.json');identity=fit['perception_identity'];schema=read(a.schema);rules=read(a.rules)
 dev=pack(a.dev_pack,identity);cal=pack(a.cal_pack,identity)
 for path in [a.dev_pack,a.cal_pack]:
  if read(path.with_suffix('.json')).get('rgb_input_transform',{'kind':'native'})!=fit.get('rgb_input_transform',{'kind':'native'}):raise ValueError('fit/Dev/Cal camera encoding differs')
 if not np.all(dev['cohort']=='development'):raise ValueError('only new development rows are allowed here')
 if read(a.cal_pack.with_suffix('.json')).get('role')!='calibration_only':raise ValueError('separate Cal receipt required')
 for field in ['ids','pixel_sha256']:
  if set(dev[field])&set(cal[field]):raise ValueError('Dev/Cal overlap')
 env=SceneEnvironment(a.environment_bundle)
 dv=environment_vectors(dev,a.dev_environment,schema,env);cv=environment_vectors(cal,a.cal_environment,schema,env)
 de=env.predict(dv);ce=env.predict(cv);target=support_aware_targets(dev['counts']);ct=support_aware_targets(cal['counts'])
 records={r['tag']:r for r in fit['records']};quality={};predictions={};models={};prediction_npz={};cost={}
 for tag,r in records.items():
  if r['perception_identity']!=identity:raise ValueError('model identity differs')
  for name,digest in r['model_sha256'].items():
   if sha256_file(a.models/name)!=digest:raise ValueError('model changed')
  dx=feature_matrix(dev,schema,r['columns']);cx=feature_matrix(cal,schema,r['columns'])
  model=SpatialQualityGP.load(a.models/r['models'][0])if r['kind']=='GP'else[PortableForest.load(a.models/f)for f in r['models']]
  before=time.monotonic()
  if r['kind']=='GP':dm,dc=model.predict(dx,observation=r['task']=='quality');cm,cc=model.predict(cx,observation=r['task']=='quality')
  else:dm=np.column_stack([v.predict(dx)for v in model]);cm=np.column_stack([v.predict(cx)for v in model]);dc=cc=None
  cost[tag]=time.monotonic()-before;models[tag]=model
  if r['task']=='quality':
   mean=np.clip(dm[:,0],0,1);cmean=np.clip(cm[:,0],0,1)
   scale=np.sqrt(np.maximum(dc[:,0,0],1e-6))if dc is not None else np.ones(len(dm))
   cscale=np.sqrt(np.maximum(cc[:,0,0],1e-6))if cc is not None else np.ones(len(cm))
   valid=np.isfinite(ct['whole_frame_iou']);residual=np.sort((ct['whole_frame_iou'][valid]-cmean[valid])/cscale[valid])
   quality[tag]=quality_summary(target['whole_frame_iou'],mean,dev['site'])
   predictions[tag]=dict(mean=mean,scale=scale,residual=residual);prediction_npz[tag+'_qmean']=mean
  else:
   utility,sd=gaussian_utility(dm,dc)if dc is not None else(dm@np.array([1.,.25,.5]),np.zeros(len(dm)))
   predictions[tag]=dict(mean=dm,utility=utility,sd=sd,x=dx)
   prediction_npz[tag+'_error_mean']=dm;prediction_npz[tag+'_sd']=sd
  print('DEV',tag,quality.get(tag,{}).get('road_macro_mae'),flush=True)
 best_mae=min(v['road_macro_mae']for v in quality.values())
 near=[t for t,m in quality.items()if m['road_macro_mae']<=best_mae+rules['quality_mae_tie']]
 qtag=min(near,key=lambda t:(records[t]['kind']!='GP',len(records[t]['columns']),records[t]['cv_loss'],t))
 grouping_map=dict(cluster='environment_cluster',weather='predicted_weather',lighting='predicted_lighting',appearance='appearance_bin')
 groups={};references={}
 for key in rules['grouping']:
  dg=np.zeros(len(dv),int)if key=='global'else de[grouping_map[key]].copy();cg=np.zeros(len(cv),int)if key=='global'else ce[grouping_map[key]].copy()
  if key!='global':dg[de['environment_ood']]=-1;cg[ce['environment_ood']]=-1
  groups[key]=dg;references[key]=fit_environment_reference(ct['whole_frame_iou'],cg,cal['site'],cal['xy'],eligible=ct['near']['gt_pixels']>=50)
 n=len(dv);windows=[np.arange(i,min(n,i+rules['window']))for i in range(0,n,rules['window'])]
 budget=sum(int(math.ceil(len(w)*rules['fraction']))for w in windows);candidates=[]
 def select(score,sd,policy,covariance=None,noise=None):
  selected=[]
  for idx in windows:
   count=int(math.ceil(len(idx)*rules['fraction']))
   take,_,_=select_supported_review(dev['ids'][idx],score[idx],sd[idx],groups[policy['grouping']][idx],count,
    beta=policy['beta'],balanced_floor=policy['balanced_floor'],audit_fraction=policy['audit_fraction'],
    information_fraction=policy['information_fraction'],information_mode=policy['information_mode'],
    covariance=covariance[np.ix_(idx,idx)]if covariance is not None else None,noise_variance=noise,seed=rules['seed_per_window'])
   selected.extend(idx[take].tolist())
  return np.array(selected,int)
 def assess(tag,policy,score,sd,cov=None,noise=None):
  selected=select(score,sd,policy,cov,noise)
  result=dict(tag=tag,quality_tag=qtag,policy=policy,metrics=metrics(selected,dev,target),selected_ids=dev['ids'][selected].tolist())
  candidates.append(result)
 for tag,r in records.items():
  if r['task']!='errors':continue
  pr=predictions[tag];cov=noise=None
  if r['kind']=='GP':
   cov=models[tag].posterior_covariance(pr['x'],contrast=np.array([1.,.25,.5]))
   noise=max(float(models[tag].noise_variance*np.sum((np.array([1.,.25,.5])*models[tag].y_scale_)**2)),1e-8)
  for grouping in rules['grouping']:
   for floor in rules['balanced_floor']:
    for beta in rules['gp_beta']if r['kind']=='GP'else[0.]:
     audits=[(0.,'pointwise')]
     if r['kind']=='GP'and beta==0:
      audits += [(v,mode)for v in rules['information_fractions']if v>0 for mode in ['pointwise','conditional']]
     for info,mode in audits:
      policy=dict(mode='supported_utility',grouping=grouping,beta=beta,balanced_floor=floor,audit_fraction=.1,
       information_fraction=info,information_mode=mode,utility_weights=[1.,.25,.5])
      assess(tag,policy,pr['utility'],pr['sd'],cov,noise)
 first_error=next(t for t,r in records.items()if r['task']=='errors'and r['kind']=='RF')
 for grouping in rules['grouping']:
  q=predictions[qtag];cutoff=thresholds(references[grouping],groups[grouping],unsupported=de['environment_ood'])
  score=calibrated_priority(q['mean'],q['residual'],scale=q['scale'],threshold=cutoff)
  for floor in rules['balanced_floor']:
   policy=dict(mode='quality_probability',grouping=grouping,beta=0.,balanced_floor=floor,audit_fraction=.1,
    information_fraction=0.,information_mode='pointwise',utility_weights=[1.,.25,.5],reference=references[grouping])
   assess(first_error,policy,score,np.zeros(n))
 selected,baseline=choose(candidates,records,rules)
 # Same-window random and GT oracle bounds are diagnostics; neither enters the selector inputs.
 rng=np.random.default_rng(291129);random=[]
 for repeat in range(100):
  chosen=np.concatenate([rng.choice(idx,int(math.ceil(len(idx)*rules['fraction'])),replace=False)for idx in windows])
  random.append(metrics(chosen,dev,target))
 oracle=np.concatenate([idx[np.argsort(-target['review_utility'][idx],kind='stable')[:int(math.ceil(len(idx)*rules['fraction']))]]for idx in windows])
 random_values=[v['utility_road_macro']for v in random if v['utility_road_macro']is not None]
 document=dict(version='deterministic-windowed-review-dev-1',perception_identity=identity,selected_quality_tag=qtag,
  quality_scores=quality,selected=selected,global_control=baseline,candidates=candidates,
  random100_utility_macro_mean=float(np.mean(random_values))if random_values else None,
  oracle_windowed=metrics(oracle,dev,target),window=rules['window'],population=n,selected_budget=budget,
  environment=dict(ood_fraction=float(de['environment_ood'].mean()),representation=env.representation,
   method=env.spec['method'],k=env.spec['k'],scope='Existing RGB environment reused; tag accuracy/cluster contingency reported separately.'),
  prediction_seconds_dev_plus_cal=cost,timing_used_to_select=False,confirmation_accessed=False,
  input_sha256={key:sha256_file(path)for key,path in dict(dev=a.dev_pack,cal=a.cal_pack,schema=a.schema,rules=a.rules,models=a.models/'fit_complete.json',environment=a.environment_bundle/'environment_manifest.json').items()},
  source_sha256=sha256_file(Path(__file__)))
 save(a.output/'selection.json',document);save(a.output/'policy.json',selected['policy'])
 np.savez_compressed(a.output/'predictions.npz',ids=dev['ids'],**prediction_npz,**de)
 (a.output/'_SUCCESS').write_text(sha256_file(a.output/'selection.json')+'\n')
 print('SELECTED',qtag,selected['tag'],selected['policy'],selected['metrics']['utility_road_macro'],flush=True)
if __name__=='__main__':main()
