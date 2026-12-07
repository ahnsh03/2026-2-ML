"""Freeze inputs, geographic cross-fit assignment, replay and the paired experiment."""
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np

STUDY=Path(__file__).resolve().parent
ML=STUDY.parents[1]
PILOT=ML/'outputs/pilot_20480_20261205/revalidation'
CORR=ML/'outputs/junction_dash_audit_20261207/full_release'
ARCHIVE=Path('/mnt/g/MORAI-Dataset')
OUT=STUDY/'locked'
F0='a26311b3af4e92880f632509eff3c81defc1b95135f5b463c7a08e5b6e23d24b'
ARMS=['Random','OLS','RF','GP']
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(p):
    with Path(p).open() as f:return [json.loads(line) for line in f if line.strip()]
def write(p,content):
    if p.exists():
        if p.read_bytes()!=content:raise ValueError(f'locked output changed: {p}')
    else:
        tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_bytes(content);tmp.replace(p)
def save(p,data):
    write(p,(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def save_rows(p,data):
    write(p,b''.join((json.dumps(r,separators=(',',':'),ensure_ascii=False)+'\n').encode() for r in data))
def main():
    OUT.mkdir(exist_ok=True)
    ds=json.loads((CORR/'datasets.json').read_text());assert (CORR/'_SUCCESS').is_file()
    for k,d in ds.items():assert sha(d['manifest'])==d['manifest_sha256'],k
    parent=next((ML/'checkpoints').glob('*_v6*/best_mean.pt'));assert sha(parent)==F0
    original=rows(PILOT/'evaluation_join.jsonl')
    pixel={}
    for z in sorted((PILOT/'features').glob('shard_*.npz')):
        rec=json.loads(z.with_suffix('.json').read_text());assert sha(z)==rec['sha256'] and rec['checkpoint_sha256']==F0
        with np.load(z) as a:pixel.update(zip(a['ids'].tolist(),a['pixel_sha256'].tolist()))
    assert len(pixel)==20480
    split=np.load(PILOT/'split.npz');np.testing.assert_array_equal(split['ids'],[r['id'] for r in original])
    linkfold={r['link']:int(f) for r,f in zip(original,split['fold'])}
    for f in range(5):
        test={r['link'] for r,i in zip(original,split['fold']) if i==f}
        assert test.isdisjoint(r['link'] for r,flag in zip(original,split[f'fit{f}']|split[f'cal{f}']) if flag)
    override={x['sample_id']:x for x in rows(CORR/'overrides.jsonl')}
    original_sem={r['id']:r['semantic_sha'] for r in original}
    assert len(override)==1988
    existing=rows(ARCHIVE/'releases/m-v6-r1-20261128/portable/replay.jsonl')
    retained=rows(ARCHIVE/'releases/m-v6-r4-20261202/portable/retention.jsonl')
    used={}
    legacy={}
    for k,batch in [('mv6_train',existing),('mv6_val',retained)]:
        expected=rows(ds[k]['manifest'])
        assert {r['sample_id']:r['image'] for r in expected}=={r['sample_id']:r['image'] for r in batch}
        used[k]={r['pixel_sha256'] for r in batch}
        assert len(used[k])==len(batch)
        for r in batch:
            r['archive_cache']={n:'replay-cache/'+r['cache_relative']+'/'+n for n in r['archive_cache']}
        save_rows(OUT/(k+'.jsonl'),batch);legacy[k]=len(batch)
    counts={};roads={};actual={}
    for k in ['round1','round2','round3','general_validation','confirmation']:
        d=ds[k];batch=rows(d['manifest']);root=Path(d['data_root'])
        if 'candidate_rgb_manifest' in d:
            assert sha(d['candidate_rgb_manifest'])==d['candidate_rgb_sha256']
            cand=rows(d['candidate_rgb_manifest'])
            assert {r['sample_id'] for r in cand}=={r['sample_id'] for r in batch}
        out=[]
        for r in batch:
            key=r['sample_id'];image=root/r['image'];sem=root/r['semantic']
            image='archive/'+str(image.relative_to(ARCHIVE))
            if k=='round1' and key in override:
                corrected=override[key]['outputs']['semantic']
                assert sem==(CORR/corrected['path']).resolve() and corrected['sha256']==r['expected_sha256']['semantic'] and sha(sem)==corrected['sha256']
                assert original_sem[key]==override[key]['source_semantic_sha256']
                sem='corrected/'+str(sem.relative_to(CORR.parent))
            else:
                sem='archive/'+str(sem.relative_to(ARCHIVE))
                if k=='round1':assert original_sem[key]==r['expected_sha256']['semantic']
            link=r.get('link',r.get('site'));weather=r['weather'];hour=r['hour']
            weather=weather if isinstance(weather,int) else ['Sunny','Cloudy','Foggy','Storm','Rainy','Snowy'].index(weather)
            pix=pixel[key] if k=='round1' else r['expected_pixel_sha256']
            rec=dict(sample_id=key,image=image,semantic=sem,expected_sha256=r['expected_sha256'],expected_pixel_sha256=pix,
                     view='front',original_hw=[720,1280],site=link,weather=weather,hour=hour,
                     xy=r.get('xy',[r.get('x'),r.get('y')]),parent_session_id=r.get('parent_session_id',r.get('collection')),
                     adaptation_role='candidate_pool' if k.startswith('round') else 'evaluation',source_role=k,
                     stratum=r.get('stratum',''),fold=linkfold.get(link,int(hashlib.sha256(link.encode()).hexdigest()[:8],16)%5))
            out.append(rec)
        if k=='round1':np.testing.assert_array_equal([r['sample_id'] for r in out],split['ids'])
        used[k]={r['expected_pixel_sha256'] for r in out}
        assert len({r['sample_id'] for r in out})==len(used[k])==len(out)==d['usable_rows']
        save_rows(OUT/(k+'.jsonl'),out);counts[k]=len(out)
        roads[k]=set(r['site'] for r in out)
        actual[k]=dict(Counter(r['stratum'] for r in out))
    intersect={}
    for i,(k,px) in enumerate(used.items()):
        for l,py in list(used.items())[:i]:
            intersect[k+' vs '+l]=len(px&py)
    assert not any(intersect.values()),intersect
    policy_path=ARCHIVE/'releases/ml-general-road-validation-v1/offline_cycle_policy.json'
    policy=json.loads(policy_path.read_text());assert [policy[t] for t in ['near_fp_min','far_fp_min','offroad_fp_min']]==[50,50,100]
    protocol=json.loads((PILOT/'nonjunction_cycle/duration_18k/training_protocol.json').read_text())
    protocol['selection_arms']=ARMS
    save(OUT/'train_protocol.json',protocol)
    save(OUT/'experiment.json',dict(parent_sha256=F0,protocol_sha256=sha(OUT/'train_protocol.json'),policy=policy,
        arms=ARMS,architecture='TwinLiteNet+ Medium, EMA parent independently reset for each round/arm',selector='joint28, same 1400 fit examples per geographic fold for OLS, RF, GP; calibrated score percentile; gates before ranking; random unfiltered',rf=dict(n_estimators=300,min_samples_leaf=4,max_features=1.,random_state=20261205),gp='historical joint28 fold hyperparameters fixed before results, corrected targets refitted',ranking='gate then descending calibrated weighted error utility; if fewer than 4096 gated eligible, register shortfall and rank remainder by descending estimated gate margin',round_assignment='pilot fold for known road; deterministic SHA-256(link) modulo five for new roads',round1='development cross-fit on historical pilot geography',round2_and_3='frozen selectors transferred from corrected round1; no target or simulator metadata as feature; road used only for cross-fit routing',budget=4096,full_dataset_counts={**counts,**legacy},strata=actual,pixel_overlaps=intersect,confirmation_link_overlap={k:sorted(roads[k]&roads['confirmation']) for k in counts if k.startswith('round')},manifest_hashes={p.stem:sha(p) for p in sorted(OUT.glob('*.jsonl'))},corrected_manifest_hashes={k:d['manifest_sha256'] for k,d in ds.items()},overrides_sha256=sha(CORR/'overrides.jsonl'),policy_sha256=sha(policy_path),primary='confirmation 2160, six weather x 24 hours x three road cells equally weighted at 18000; 10000 secondary; report every model, one seed per arm',evaluation='same fixed general-road 1260 JPEG90, new confirmation 2160 JPEG90, original 1404 retention lossless; same model/sets for every arm',geometry_profile='roi9-front-v1'))
    print(counts,intersect,flush=True)
if __name__=='__main__':main()
