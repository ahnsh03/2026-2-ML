"""Export lossless fitted-model input projections after Dev selection, before Cal."""
from pathlib import Path
import argparse,json,copy
import numpy as np
from common.bridge import sha256_file
from quality_estimation.compact_inputs import compact_gp,compact_forest,forest_used_columns
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.portable_forest import PortableForest
from quality_estimation.region_feature_views import feature_matrix

def read(path):return json.loads(Path(path).read_text())
def save(path,d):Path(path).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for name in ['models','schema','verification-pack','output']:p.add_argument('--'+name,type=Path,required=True)
 p.add_argument('--tags',nargs='+',required=True);a=p.parse_args()
 if a.output.exists():raise ValueError('preserve an existing compiled export')
 a.output.mkdir(parents=True);(a.output/'models').mkdir()
 fit=read(a.models/'fit_complete.json');records={r['tag']:r for r in fit['records']};schema=read(a.schema)
 with np.load(a.verification_pack)as z:
  # No GT array is read: this verifies the same fitted function, not its accuracy.
  data={k:z[k]for k in ['rgb','output','relations','uncertainty','morphology']}
 exported=[];proof=[]
 for tag in a.tags:
  record=records[tag];columns=record['columns'];x=feature_matrix(data,schema,columns)
  paths=[a.models/name for name in record['models']]
  for name,path in zip(record['models'],paths):
   if sha256_file(path)!=record['model_sha256'][name]:raise ValueError('source model changed')
  if record['kind']=='GP':
   original=SpatialQualityGP.load(paths[0]);compiled,keep=compact_gp(original)
   before=original.predict(x);after=compiled.predict(x[:,keep])
   mean_delta=float(np.max(abs(before[0]-after[0])));cov_delta=float(np.max(abs(before[1]-after[1])))
   latent_delta=float(np.max(abs(original.posterior_covariance(x[:80])-compiled.posterior_covariance(x[:80,keep]))))
   if max(mean_delta,cov_delta,latent_delta)>1e-12:raise ValueError('GP projection changed the fitted function')
   destination=a.output/'models'/(tag+'_compiled.npz');compiled.save(destination);outputs=[destination]
  else:
   original=[PortableForest.load(path)for path in paths];keep=forest_used_columns(original);compiled=[compact_forest(m,keep)for m in original]
   mean_delta=max(float(np.max(abs(left.predict(x)-right.predict(x[:,keep]))))for left,right in zip(original,compiled))
   cov_delta=latent_delta=0.
   if mean_delta!=0:raise ValueError('forest projection changed the fitted function')
   outputs=[]
   for j,m in enumerate(compiled):
    destination=a.output/'models'/(tag+'_compiled_'+str(j)+'.npz');m.save(destination);outputs.append(destination)
  new=copy.deepcopy(record);new.update(tag=tag+'_compiled',columns=np.array(columns)[keep].tolist(),
   source_training_ordered_features=columns,source_training_feature_count=len(columns),inference_feature_count=len(keep),
   source_model_record_sha256=sha256_file(a.models/(tag+'_record.json')),source_models_sha256=record['model_sha256'],
   models=[str(path.relative_to(a.output))for path in outputs],model_sha256={str(path.relative_to(a.output)):sha256_file(path)for path in outputs},
   compiler_source_sha256=sha256_file(Path(__file__)),projection_retrains_model=False)
  save(a.output/(new['tag']+'_record.json'),new);exported.append(new)
  proof.append(dict(source_tag=tag,compiled_tag=new['tag'],source_columns=len(columns),inference_columns=len(keep),
   removed=np.array(columns)[np.setdiff1d(np.arange(len(columns)),keep)].tolist(),mean_max_difference=mean_delta,
   observation_covariance_max_difference=cov_delta,latent_covariance_max_difference=latent_delta,
   source_training_view_unchanged=True))
 save(a.output/'fit_complete.json',dict(records=exported,perception_identity=fit['perception_identity'],rgb_input_transform=fit.get('rgb_input_transform',{'kind':'native'}),
  fit_pack_sha256=fit['fit_pack_sha256'],source_fit_complete_sha256=sha256_file(a.models/'fit_complete.json'),
  scope='Lossless inference projection only; original fitting/HPO/training widths preserved in every record.'))
 save(a.output/'projection_proof.json',dict(records=proof,verification_pack_sha256=sha256_file(a.verification_pack),GT_used=False,
  source_sha256=sha256_file(Path(__file__))))
 (a.output/'_SUCCESS').write_text(sha256_file(a.output/'fit_complete.json')+'\n');print(json.dumps(proof),flush=True)
if __name__=='__main__':main()
