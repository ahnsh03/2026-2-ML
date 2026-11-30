"""Combine role-explicit fitting packs without changing source arrays or pixels."""
from pathlib import Path
import argparse,json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.fit_population import require_fitting_population
from scripts.experiments.visibility_cycle_20261130.combine_roles import stratified_take


def load(path):
    with np.load(path,allow_pickle=False)as z:return {k:z[k]for k in z.files}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve explicit fitting populations')
    recipe=json.loads(a.recipe.read_text());parts=[];all_ids=set();all_pixels=set();schema=None;identity=None;transform=None
    kinds=['rgb','output','relations','uncertainty','morphology']
    for entry in recipe['sources']:
        pack,index,schema_path,target=[Path(entry[k])for k in ['pack','index','schema','target']]
        receipt=json.loads(pack.with_suffix('.json').read_text());tr=json.loads(target.with_suffix('.json').read_text())
        if receipt['sha256']!=sha256_file(pack)or tr['sha256']!=sha256_file(target):
            raise ValueError('source feature/target bytes changed')
        d=load(pack);t=load(target);s=json.loads(schema_path.read_text())
        require_fitting_population(d['ids'].tolist(),index,receipt)
        if receipt['schema_sha256']!=sha256_file(schema_path):raise ValueError('source schema changed')
        if any(not np.array_equal(d[k],t[k])for k in ['ids','input_pixel_sha256','counts']):
            raise ValueError('source target membership, encoded pixels or raw counts differ')
        if tr['perception_identity']!=receipt['perception_identity']:raise ValueError('source target identity differs')
        if schema is not None and any(schema[k]!=s[k]for k in ['profile','regions_sha256']+kinds):
            raise ValueError('source feature meanings/order differ')
        if identity is not None and(identity!=receipt['perception_identity']or transform!=receipt['rgb_input_transform']):
            raise ValueError('source perception or JPEG transform differs')
        identity=receipt['perception_identity'];transform=receipt['rgb_input_transform']
        schema={k:s[k]for k in ['profile','regions_sha256']+kinds}
        take=stratified_take(d,int(entry['budget']),int(recipe['seed']))
        rows=json.loads(index.read_text())['quality_fit']['rows']
        ids=set(d['ids'][take].tolist());pixels=set(d['pixel_sha256'][take].tolist())
        if len(ids)!=len(take)or len(pixels)!=len(take)or all_ids&ids or all_pixels&pixels:
            raise ValueError('selected fitting IDs/RGB duplicate across sources')
        all_ids|=ids;all_pixels|=pixels
        parts.append(dict(data={k:v[take]for k,v in d.items()},target={k:v[take]for k,v in t.items()},
            rows=[dict(rows[i],adaptation_role='quality_fit',current_quality_role='quality_fit')for i in take],
            provenance=dict(feature_sha256=sha256_file(pack),target_sha256=sha256_file(target),
                index_sha256=sha256_file(index),schema_sha256=sha256_file(schema_path),available=len(d['ids']),
                selected=len(take),selection='Proportional source group/weather/hour strata; seed fixed before target inspection',
                omitted_feature_arrays=sorted(set(d)-set(kinds)-{'ids','counts','y','pixel_sha256','input_pixel_sha256','group','site','cohort','weather','hour','xy'}))))
    rows=[r for part in parts for r in part['rows']]
    if not 30<=len(rows)<=2500:raise ValueError('bounded exact-GP fitting budget required')
    feature_keys=kinds+['ids','counts','y','pixel_sha256','input_pixel_sha256','group','site','cohort','weather','hour','xy']
    target_keys=['ids','counts','pixel_sha256','input_pixel_sha256','stats_r0','stats_r1','stats_r2',
                 'stats_coherent_contrast02_band16_r1','stats_coherent_contrast02_band32_r1']
    d={k:np.concatenate([part['data'][k]for part in parts])for k in feature_keys}
    t={k:np.concatenate([part['target'][k]for part in parts])for k in target_keys}
    a.output.mkdir(parents=True);schema['version']='compact-shared-fitted-candidate-schema-1'
    (a.output/'schema.json').write_text(json.dumps(schema,indent=2)+'\n')
    (a.output/'index.json').write_text(json.dumps(dict(quality_fit=dict(simulator_release='Explicit historical+26.R1 fitting sources',rows=rows)),indent=2)+'\n')
    pack=a.output/'quality_fit.npz';target=a.output/'targets.npz'
    np.savez_compressed(pack,**d);np.savez_compressed(target,**t)
    common=dict(perception_identity=identity,checkpoint_sha256=identity['checkpoint_sha256'],
        perception_weights='model_state_dict',rgb_input_transform=transform,
        index_sha256=sha256_file(a.output/'index.json'),n=len(rows),role='quality_fit',sources=[part['provenance']for part in parts],
        recipe_sha256=sha256_file(a.recipe),source_sha256=sha256_file(Path(__file__)),RGB_copies=0,
        roles_changed=False,held_out_rows_added=0)
    pack.with_suffix('.json').write_text(json.dumps(dict(common,sha256=sha256_file(pack),schema_sha256=sha256_file(a.output/'schema.json')),indent=2)+'\n')
    target.with_suffix('.json').write_text(json.dumps(dict(common,sha256=sha256_file(target)),indent=2)+'\n')
    require_fitting_population(d['ids'].tolist(),a.output/'index.json',json.loads(pack.with_suffix('.json').read_text()))
    (a.output/'complete.json').write_text(json.dumps(dict(rows=len(rows),feature_sha256=sha256_file(pack),
        target_sha256=sha256_file(target),cross_source_RGB_duplicates=0),indent=2)+'\n')
    print('COMPLETE',len(rows),'role-explicit rows; no Cal/Dev or RGB copies',flush=True)


if __name__=='__main__':main()
