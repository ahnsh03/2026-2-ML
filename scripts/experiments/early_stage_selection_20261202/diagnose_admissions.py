"""Describe condition coverage and redundancy after GT-free admissions are sealed.

Simulator tags are used only for descriptive auditing, never selection. GP
feature-space distance is not semantic scene diversity or a failure metric.
"""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['source','predictions','features','frozen-model','banks','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    if a.output.exists():raise ValueError('Preserve previous diagnostics')
    read_rows=lambda p:[json.loads(s)for s in p.read_text().splitlines()if s.strip()]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    source=read_rows(a.source);pred=read_rows(a.predictions);pack=np.load(a.features,allow_pickle=False);model=np.load(a.frozen_model,allow_pickle=False)
    ids=pack['ids'].tolist();lookup={sid:i for i,sid in enumerate(ids)}
    if len(lookup)!=len(ids)or ids!=[r['sample_id']for r in pred]or set(ids)!={r['sample_id']for r in source}:raise ValueError('Population identities differ')
    source_by_id={r['sample_id']:r for r in source};ordered=[source_by_id[s]for s in ids]
    names=pack['ordered_features'].tolist();x=pack['X'][:,[names.index(n)for n in model['feature_names_'].tolist()]]
    x=(x[:,model['selected_']]-model['x_mean_'])/model['x_scale_']*model['x_weight_']
    q=np.array([r['estimated_iou']for r in pred]);ep=np.array([r['quality_epistemic_sd']for r in pred]);groups=np.array([r['environment_cluster']for r in pred]);by_bank=[];histograms=[]
    a.output.mkdir(parents=True)
    for path in sorted(a.banks.glob('*_RGB.jsonl')):
        rows=read_rows(path);indices=np.array([lookup[r['sample_id']]for r in rows])
        if len(set(indices))!=len(indices):raise ValueError('Duplicate bank membership')
        y=x[indices];d=cdist(y,y,'sqeuclidean');np.fill_diagonal(d,np.inf)
        nearest=np.sqrt(d.min(1)/x.shape[1]);coverage=[]
        for start in range(0,len(x),512):coverage.extend(np.sqrt(cdist(x[start:start+512],y,'sqeuclidean').min(1)/x.shape[1]).tolist())
        chosen=[ordered[i]for i in indices]
        n=len(indices);sessions={r.get('parent_session_id')for r in chosen};sessions.discard(None)
        condition_counts=np.array(list(__import__('collections').Counter((r['site'],r['weather'],r['hour'])for r in chosen).values()),float)
        by_bank.append(dict(bank=path.stem,rows=n,RGB_sha256=sha(path),GP_mean_estimated_IoU=float(q[indices].mean()),
            GP_mean_epistemic_sd=float(ep[indices].mean()),nominal17_through05_fraction=float(np.mean([r['hour']>=17 or r['hour']<=5 for r in chosen])),
            distinct_capture_sessions=len(sessions),distinct_site_weather_hour_cells=len(condition_counts),
            effective_site_weather_hour_cells=float(1/np.sum((condition_counts/n)**2)),
            occupied_RGB_groups=int(len(set(groups[indices]))),
            GP_input_nearest_neighbor_median=float(np.median(nearest)),
            pool_to_bank_GP_input_distance_mean=float(np.mean(coverage)),pool_to_bank_GP_input_distance_p90=float(np.quantile(coverage,.9))))
        for kind,values,count in [('weather',[r['weather']for r in chosen],6),('hour',[r['hour']for r in chosen],24),('RGB_group',groups[indices].tolist(),int(groups.max()+1))]:
            for k in range(count):histograms.append(dict(bank=path.stem,kind=kind,value=k,rows=values.count(k),fraction=values.count(k)/n))
    for name,data in [('bank_diagnostics.csv',by_bank),('bank_condition_histograms.csv',histograms)]:
        with(a.output/name).open('w',newline='')as out:
            writer=csv.DictWriter(out,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
    receipt=dict(version='sealed-admission-descriptive-audit-1',banks=len(by_bank),rows_in_pool=len(ids),
        GP_active_feature_count=x.shape[1],uses_GT=False,uses_simulator_tags='Descriptive histograms only, after admission; no ranking changes',
        source_files_sha256={name:sha(path)for name,path in [('source',a.source),('predictions',a.predictions),('features',a.features),('frozen_GP',a.frozen_model)]},
        scope='Descriptive GP-input distances and capture-condition counts, not independent semantic diversity, human visibility, or retraining causality. Nominal17..05 is a simulator-hour bin, not ground-truth darkness.')
    (a.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
