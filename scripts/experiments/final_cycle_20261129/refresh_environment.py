"""One fixed-recipe RGB context refresh; new Dev can retain the old environment.

No extra feature/K search is performed. Weather/hour/native marking support
are offline labels. Runtime classifiers and clusters receive RGB descriptors.
"""
from pathlib import Path
import argparse,json,sys,time,shutil
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score,adjusted_rand_score,adjusted_mutual_info_score
from faiss.contrib.e_means import NumpyEmeans
from common.bridge import sha256_file
from quality_estimation.portable_forest import PortableForest
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.scene_environment import SceneEnvironment,PHOTO_COLUMNS,photo_summary
try:from .select_review import environment_vectors
except ImportError:from select_review import environment_vectors
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'environment_cycle_20261127'))
from study_data import folds
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scene_cycle_20261128'))
from fit_environment import semantic_mapping,lighting
from assess_environment_context import classification


def read(path):return json.loads(Path(path).read_text())
def save(path,d):path.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def npz(path):
    with np.load(path)as z:return {k:z[k]for k in z.files}

def marking_presence(data):
    if 'gt_region_pixels'in data:
        pixels=np.asarray(data['gt_region_pixels'])
        if pixels.ndim!=2 or pixels.shape[1]!=9 or not np.isfinite(pixels).all()or(pixels<0).any():raise ValueError('invalid native GT support')
        return(pixels[:,[6,7]].sum(1)>=50).astype(int)
    return(support_aware_targets(data['counts'])['scene_gt_class']==2).astype(int)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['fit-pack','fit-histograms','schema','dev-pack','dev-histograms','reference','rules','output']:
        p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve the RGB environment experiment')
    a.output.mkdir(parents=True);out=a.output/'fit';out.mkdir()
    schema=read(a.schema);data=npz(a.fit_pack);h=npz(a.fit_histograms);hist=h['X'];columns=h['columns'].tolist()
    if h['ids'].tolist()!=data['ids'].tolist():raise ValueError('environment fitting IDs differ')
    dev=npz(a.dev_pack)
    for field in ['ids','pixel_sha256']:
        if set(data[field])&set(dev[field]):raise ValueError('environment fit/Dev overlap')
    if not np.all(dev['cohort']=='development'):raise ValueError('new Dev only')
    raw=data['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]];photo=photo_summary(raw)
    photo_scaler=StandardScaler().fit(photo);illumination_edges=np.quantile(photo[:,0],[.2,.6]);appearance=np.digitize(photo[:,0],illumination_edges)
    target=dict(weather=data['weather'].astype(int),lighting=lighting(data['hour']),
                presence=marking_presence(data))
    scores={};oof={};splits=folds(data['xy'])
    for name,truth in target.items():
        classes=list(range(dict(weather=6,lighting=3,presence=2)[name]))
        values=np.zeros((len(hist),len(classes)));fold_scores=[]
        def model():return RandomForestClassifier(n_estimators=160,max_depth=16,min_samples_leaf=2,max_features=.5,
            class_weight='balanced_subsample',random_state=281128,n_jobs=2)
        for train,val in splits:
            fitted=model().fit(hist[train],truth[train])
            if fitted.classes_.tolist()!=classes:raise ValueError('missing buffered fitting class')
            values[val]=fitted.predict_proba(hist[val]);fold_scores.append(float(balanced_accuracy_score(truth[val],values[val].argmax(1))))
        full=model().set_params(n_estimators=160).fit(hist,truth)
        portable=PortableForest.from_sklearn(full,columns,dict(profile=schema['profile'],regions_sha256=schema['regions_sha256'],
            target=name,scope='RGB-only classifier; labels are offline SDK/native-GT context, not inference-time inputs.'))
        portable.save(out/(name+'.npz'));oof[name]=values
        scores[name]=dict(fold_balanced_accuracy=fold_scores,crossfit_balanced_accuracy=float(balanced_accuracy_score(truth,values.argmax(1))))
        print('RGB REFRESH',name,scores[name],flush=True)
    scaler=StandardScaler().fit(hist);scaled=scaler.transform(hist);pca=PCA(16,whiten=True,random_state=281128).fit(scaled)
    np.savez_compressed(out/'transforms.npz',hist_mean=scaler.mean_,hist_scale=scaler.scale_,pca_mean=pca.mean_,
        pca_components=pca.components_,pca_variance=pca.explained_variance_,photo_mean=photo_scaler.mean_,photo_scale=photo_scaler.scale_,illumination_edges=illumination_edges)
    embedding=np.c_[np.sqrt(np.maximum(np.c_[oof['weather'],oof['presence']],0)),np.clip(photo_scaler.transform(photo),-3,3)*.25]
    active=np.flatnonzero(embedding.var(0)>1e-12);xx=np.ascontiguousarray(embedding[:,active],np.float32);records=[]
    for method in ['official_e_means_ep20','lloyd']:
        current=[];assigned=[]
        for seed in [281128,281129,281130]:
            began=time.monotonic()
            centers=NumpyEmeans(xx.shape[1],16,seed=seed,nepochs=20).train(xx)[0]if method!='lloyd'else KMeans(16,n_init=3,max_iter=100,random_state=seed).fit(xx).cluster_centers_
            distance=cdist(xx,centers,'sqeuclidean');groups=distance.argmin(1);assigned.append(groups)
            path=out/f'photo12_{method}_k16_s{seed}.npz';np.savez_compressed(path,centers=centers,active=active,train_assigned=groups)
            record=dict(representation='photo12',method=method,k=16,seed=seed,nepochs=20 if method!='lloyd'else None,
                model=path.name,model_sha256=sha256_file(path),active_dimensions=len(active),inertia=float(distance.min(1).mean()),
                counts=np.bincount(groups,minlength=16).tolist(),fit_seconds=time.monotonic()-began,
                semantic_mapping={key:semantic_mapping(groups,y,16)for key,y in dict(target,appearance=appearance).items()},
                train_ami={key:float(adjusted_mutual_info_score(y,groups))for key,y in target.items()},
                cluster_distance_limits={str(g):float(np.quantile(np.sqrt(distance[groups==g,g]),.99))if(groups==g).any()else 0. for g in range(16)})
            current.append(record);records.append(record)
        ari=float(np.mean([adjusted_rand_score(assigned[i],assigned[j])for i,j in [(0,1),(0,2),(1,2)]]))
        for record in current:record['seed_ari']=ari
        print('RGB CLUSTER',method,'seed ARI',ari,flush=True)
    descriptor_transform=read(a.fit_pack.with_suffix('.json')).get('rgb_input_transform',{'kind':'native'})if a.fit_pack.with_suffix('.json').exists()else{'kind':'native'}
    spec=dict(records=records,classifier_scores=scores,classifier_ordered_features=columns,environment_ordered_features=columns+PHOTO_COLUMNS,descriptor_rgb_input_transform=descriptor_transform,
        photo_columns=PHOTO_COLUMNS,fit_rows=len(hist),cross_fitted_centroids=True,source_sha256=sha256_file(Path(__file__)),
        fit_pack_sha256=sha256_file(a.fit_pack),histogram_source_sha256=sha256_file(a.fit_histograms))
    save(out/'fit_complete.json',spec);(out/'_SUCCESS').write_text(sha256_file(out/'fit_complete.json')+'\n')
    candidate=next(v for v in records if v['method']=='official_e_means_ep20'and v['seed']==281128)
    environment=a.output/'environment';environment.mkdir()
    for name in ['weather.npz','lighting.npz','presence.npz','transforms.npz']:shutil.copyfile(out/name,environment/name)
    z=npz(out/candidate['model']);np.savez_compressed(environment/'centers.npz',centers=z['centers'],active=z['active'])
    manifest=dict(version='rgb-scene-environment-1',representation='photo12',method=candidate['method'],k=16,seed=281128,descriptor_rgb_input_transform=descriptor_transform,
        profile=schema['profile'],regions_sha256=schema['regions_sha256'],ordered_features=columns+PHOTO_COLUMNS,classifier_ordered_features=columns,
        cluster_distance_limits=candidate['cluster_distance_limits'],semantic_mapping=candidate['semantic_mapping'],minimum_weather_confidence=.5,minimum_presence_confidence=.6,
        training_source_sha256=sha256_file(out/'fit_complete.json'),artifact_sha256={path.name:sha256_file(path)for path in environment.iterdir()})
    save(environment/'environment_manifest.json',manifest)
    assessments={}
    gt=dict(weather=dev['weather'].astype(int),lighting=lighting(dev['hour']),presence=marking_presence(dev))
    for label,path in [('reference',a.reference),('refreshed',environment)]:
        model=SceneEnvironment(path);vectors=environment_vectors(dev,a.dev_histograms,schema,model);pred=model.predict(vectors)
        direct=dict(weather=pred['predicted_weather'],lighting=pred['predicted_lighting'],presence=(pred['expected_near_marking_score']>.5).astype(int))
        assessments[label]=dict(classifier={key:classification(gt[key],y,dict(weather=6,lighting=3,presence=2)[key])for key,y in direct.items()},
            weather_accuracy_by_road={str(road):float((direct['weather'][dev['site']==road]==gt['weather'][dev['site']==road]).mean())for road in np.unique(dev['site'])},
            cluster_weather=classification(gt['weather'],np.asarray(model.spec['semantic_mapping']['weather'])[pred['environment_cluster']],6),
            ood_fraction=float(pred['environment_ood'].mean()))
    rules=read(a.rules);old=assessments['reference'];new=assessments['refreshed'];failed=[]
    gain=new['classifier']['weather']['balanced_accuracy']-old['classifier']['weather']['balanced_accuracy']
    if gain<rules['minimum_weather_balanced_accuracy_gain']:failed.append('weather_minimum_gain')
    for key in ['lighting','presence']:
        if new['classifier'][key]['balanced_accuracy']<old['classifier'][key]['balanced_accuracy']-rules['maximum_other_context_accuracy_drop']:failed.append(key+'_retention')
    if candidate['seed_ari']<rules['minimum_seed_ari']:failed.append('cluster_seed_stability')
    if new['ood_fraction']>old['ood_fraction']+rules['maximum_ood_increase']:failed.append('ood_increase')
    differences=[new['weather_accuracy_by_road'][road]-value for road,value in old['weather_accuracy_by_road'].items()]
    if len(differences)<2 or np.mean(np.asarray(differences)>=-1e-12)<rules['minimum_nonworse_road_fraction']:failed.append('weather_road_consistency')
    save(a.output/'development_choice.json',dict(use_refreshed=not failed,failed_gates=failed,weather_balanced_accuracy_gain=gain,
        scores=assessments,cluster_seed_ari=candidate['seed_ari'],selected_seed=281128,selected_k=16,
        rules_sha256=sha256_file(a.rules),dev_pack_sha256=sha256_file(a.dev_pack),confirmation_accessed=False,
        scope='Single fixed-recipe fit update. Old context is retained if any prespecified guard fails; Lloyd and other seeds are diagnostic only.'))
    print('RGB CONTEXT CHOICE','refreshed'if not failed else'reference',failed,flush=True)


if __name__=='__main__':main()
