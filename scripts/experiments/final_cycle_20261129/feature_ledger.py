"""Publish a named-column purpose/variance ledger without raw rows or private paths."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.scene_environment import SceneEnvironment

DEFINITIONS={
'intensity':'Mean camera-space gray/255 on320x180 thumbnail; not physical illuminance.',
'chroma':'Mean(max RGB - min RGB)/255 on thumbnail.',
'intensity_std':'Standard deviation of normalized camera-space gray.',
'dark_channel':'Median of2x2 eroded minimum RGB/255; an appearance statistic, not calibrated fog density.',
'median_residual':'Mean absolute gray-minus3x3median gray residual/255; high-frequency/rain/noise proxy.',
'edge_density':'Fraction of thumbnail pixels selected by Canny100/200 with L2 gradient.',
'dark_fraction':'Fraction of thumbnail gray pixels below40/255.',
'glare_fraction':'Fraction of thumbnail gray pixels at or above245/255.',
'intensity_median':'Median thumbnail gray/255, robust reference illumination proxy.',
'intensity_p90_minus_p10':'Thumbnail gray90th-minus10th percentile, divided by255.',
'saturation_median':'Median HSV saturation/255 on thumbnail.',
'blue_minus_red':'Mean(B-R)/255 on thumbnail; camera color-cast proxy.',
'hue_cos':'Mean cos(hue) weighted by saturation/255; no unstable angle at gray pixels.',
'hue_sin':'Mean sin(hue) weighted by saturation/255; pair with cosine for circular hue.',
'drivable_fraction':'Mean predicted drivable support on quantized4-plane320x180 maps.',
'lane_fraction':'Mean predicted white+yellow support on quantized4-plane320x180 maps.',
'lane_probability':'Mean predicted white+yellow softmax mass, from quantized probability plane.',
'lane_weighted_entropy':'Entropy weighted by predicted lane support;0 if predicted lane support absent.',
'lane_weighted_probability':'Lane probability weighted by predicted lane support;0 if no predicted lane.',
'lane_drivable_disagreement':'Mean predicted lane support times(1-predicted drivable support); no GT.',
'top_entropy':'Mean highest10% normalized four-class entropy on unpadded360x640 float softmax.',
'internal_gap':'Largest empty-row run between occupied rows (at least2 predicted lane pixels), divided by all active ROI rows; not divided by occupied span.',
'soft_outside':'Fraction of ROI pixels where white+yellow softmax is at least0.20 but lane argmax is absent.'
}
def purpose(region,kind):
 if region=='near_minus_far':return 'Near-minus-far difference of model descriptors; not a difference of measured ROI IoUs.'
 if region.startswith('hood'):return 'Fixed visible hood as reference appearance; lighting/color/noise context, with output mass as an offroad-image-band clue.'
 if region.startswith('upper_top'):return 'Upper image appearance/context. Buildings/tunnel roofs can replace sky; not a semantic sky mask.'
 if region.startswith('upper_bottom'):return 'Horizon-side structures/objects and possible unexpected predicted lane support; image band, not semantic proof.'
 if region.startswith('far'):return 'Far image band: lane visibility, confidence and continuity; not calibrated metric range.'
 if region.startswith('near'):return 'Near image band: usable marking support and FP/FN clues; actual FP/FN labels are offline only.'
 return 'Whole-image context or confidence, complementary to local descriptors.'
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['fit-pack','schema','quality-record','error-record','environment-bundle','output']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--q-permutation',type=Path);p.add_argument('--error-permutation',type=Path);p.add_argument('--status',choices=['candidate','adopted','reference'],default='candidate')
 p.add_argument('--histogram-pack',type=Path,help='Optional RGB source descriptors aligned by unique ID for per-bin variance diagnostics')
 a=p.parse_args()
 if a.output.exists():raise ValueError('preserve existing ledger')
 a.output.mkdir(parents=True);read=lambda q:json.loads(q.read_text());schema=read(a.schema)
 q=read(a.quality_record);e=read(a.error_record);env=SceneEnvironment(a.environment_bundle)
 with np.load(a.fit_pack)as z:data={k:z[k]for k in z.files}
 uses={}
 for layer,cols in [('quality',q['columns']),('supported_error',e['columns']),('RGB_environment',env.columns)]:
  for col in cols:uses.setdefault(col,[]).append(layer)
 # Model packs intentionally exclude native histogram arrays: no fake per-bin evidence.
 modelcols=list(dict.fromkeys(q['columns']+e['columns']))
 x=feature_matrix(data,schema,modelcols);lookup={n:i for i,n in enumerate(modelcols)}
 variance={n:float(np.std(x[:,i],dtype=np.float64))for n,i in lookup.items()}
 for n in env.columns:
  if n in schema['rgb']:variance[n]=float(np.std(data['rgb'][:,schema['rgb'].index(n)],dtype=np.float64))
 if a.histogram_pack:
  with np.load(a.histogram_pack)as z:
   source_ids=z['ids'].tolist();source_columns=z['columns'].tolist();source_x=z['X']
  if len(set(source_ids))!=len(source_ids):raise ValueError('duplicate environment source IDs')
  at={key:i for i,key in enumerate(source_ids)};take=[at[key]for key in data['ids']]
  for n in env.hist_columns:variance[n]=float(np.std(source_x[take,source_columns.index(n)],dtype=np.float64))
 qp={};ep={}
 if a.q_permutation:
  d=read(a.q_permutation);qp={v['column']:v['delta_dev_mae']for v in d.get('permutation',[])}
 if a.error_permutation:
  d=read(a.error_permutation);ep={v['column']:v['balanced_brier_delta']for v in d['columns']}
 split_usage={name:{kind:0 for kind in env.models}for name in env.hist_columns}
 for kind,model in env.models.items():
  for feature,count in zip(*np.unique(model.features[model.left>=0],return_counts=True)):
   split_usage[env.hist_columns[int(feature)]][kind]=int(count)
 rows=[]
 for name,layers in uses.items():
  region,stat=name.split('.');hist='_bin'in stat
  definition=DEFINITIONS.get(stat,'')
  if hist:
   channel,binno=stat.split('_bin')
   channel_definition={'minimum_intensity':'mean of darkest10 gray pixels in each100-pixel block',
    'contrast':'(brightest10 mean - darkest10 mean)/max(1/255, their sum)',
    'hue':'saturation-weighted circular mean hue of each block, scaled to[0,1)',
    'saturation':'mean HSV saturation/255 of each block','sharpness':'mean normalized Sobel magnitude, clipped at1'}[channel]
   definition=f'Fraction of native10x10 blocks in {channel} bin{binno}/10..{int(binno)+1}/10; block ownership by center pixel; normalized within ROI. Descriptor: {channel_definition}.'
  if not definition:raise ValueError('missing purpose/definition: '+name)
  if region=='near_minus_far':definition='Pooled near descriptor minus pooled far descriptor: '+definition
  variation=variance.get(name)
  evidence='Joint validated RGB descriptor group; no individual-bin causal or ablation claim.'if hist else 'Selected view/CV and Dev diagnostics; per-column permutation is conditional on correlated substitutes.'
  rows.append(dict(feature=name,model_use=';'.join(layers),region=region,intent=purpose(region,'histogram'if hist else'model'),
   definition=definition,online_gt_required=False,fit_standard_deviation=variation,constant_on_fit=variation==0 if variation is not None else None,
   quality_dev_permutation_mae_delta=qp.get(name),error_dev_permutation_brier_delta=ep.get(name),
   environment_tree_split_references=json.dumps(split_usage[name],sort_keys=True)if name in split_usage else None,
   evidence_scope=evidence,status=a.status,
   limitation='An image region is not semantic segmentation; darkness/weather proxy is not physical failure or visibility GT.'))
 with(a.output/'feature_ledger.csv').open('w',newline='')as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 summary=dict(status=a.status,quality_columns=len(q['columns']),supported_error_columns=len(e['columns']),RGB_environment_columns=len(env.columns),
  runtime_primary_union_columns=len(uses),model_union_columns=len(modelcols),
  model_fitting_constants=[n for n in modelcols if variance[n]==0],
  environment_embedding_representation=env.representation,environment_embedding_active_dimensions=len(env.active),
  histogram_bins_not_individually_ablated=True,all_named_columns_have_intent=True,
  environment_histogram_columns_used_by_any_tree=sum(any(v.values())for v in split_usage.values()),
  environment_histogram_columns_unused_by_trees=[n for n,v in split_usage.items()if not any(v.values())],
  environment_constants_on_quality_fit_subset=[n for n in env.columns if variance.get(n)==0],
  input_sha256={key:sha256_file(path)for key,path in dict(fit=a.fit_pack,schema=a.schema,quality=a.quality_record,error=a.error_record,environment=a.environment_bundle/'environment_manifest.json').items()},
  ledger_sha256=sha256_file(a.output/'feature_ledger.csv'),source_sha256=sha256_file(Path(__file__)))
 summary['diagnostic_input_sha256']={key:sha256_file(path)for key,path in dict(quality_permutation=a.q_permutation,error_permutation=a.error_permutation,histograms=a.histogram_pack).items()if path is not None}
 (a.output/'source_snapshot.py').write_bytes(Path(__file__).read_bytes())
 (a.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print(json.dumps(summary))
if __name__=='__main__':main()
