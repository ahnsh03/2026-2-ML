"""Check training, disjoint labels, deterministic admissions and evaluation identity before release."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from verify_features import compare
P=Path(__file__).resolve().parent
OLD=P.parent/'three_round_corrected_20261207'
BANK=Path('/mnt/d/MORAI-Experiments/runs/cumulative-corrected-20261208')
I=BANK.parent/'three-round-corrected-20261207'
ARMS=['Random','OLS','RF','GP']
def j(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rs(p):return [json.loads(v) for v in p.read_text().splitlines() if v]
def locked(p,obj):
    text=json.dumps(obj,ensure_ascii=False,indent=2)+'\n'
    if p.exists():assert p.read_text()==text,p
    else:p.write_text(text)
def main():
    sources={f:sha(P/f) for f in ('seal.py','common_run.py','train.py','score.py','pack.py','evaluate.py','queue_runner.py','audit.py','runtime.sh')}
    locked(P/'locked/execution_sources.json',sources)
    if '--sources' in sys.argv:return
    old=j(OLD/'locked/experiment.json');aud=j(P/'locked/independent_audit.json')
    root_parent=old['parent_sha256'];last={a:root_parent for a in ARMS};out=[];feature_comparisons={}
    for n in (1,2,3):
        k='round'+str(n);reference=I if n==1 else BANK
        batch=rs(OLD/'locked'/(k+'.jsonl'));ids=np.asarray([v['sample_id'] for v in batch]);available=set(ids)
        for a in ARMS:
            d=reference/k/a;m=d/'model';ev=reference/'evaluation'/k/a/'18000'
            run=j(m/'run.json');assert sha(m/'run.json')==(m/'_SUCCESS').read_text().strip()
            assert run['steps']==18000 and run['seed']==20261205 and run['arm']==a
            for f,h in run['artifact_sha256'].items():assert sha(m/f)==h
            ph=run.get('training_start_checkpoint_sha256',run['initial_checkpoint_sha256']);assert last[a]==ph;last[a]=sha(m/'checkpoint.pt')
            if n==1:
                assert last[a]==next(q['weights'] for q in aud if (q['round'],q['arm'])==(k,a))
                sel=I/k/'selection'/(a+'.json')
            else:
                sel=d/'selected.json';assert sha(sel)==sel.with_suffix('.sha256').read_text().strip()
                assert j(sel)['parent']==ph and j(sel)['candidate_manifest']==old['manifest_hashes'][k]
            choice=j(sel)['ids'];assert len(set(choice))==len(choice)==4096 and set(choice)<=available
            admissions=rs(m/'new_manifest.jsonl');assert sorted(choice)==[v['sample_id'] for v in admissions]
            replay=rs(m/'replay_manifest.jsonl');all_ids=set(v['sample_id'] for v in replay)
            assert len(all_ids)==26001+4096*(n-1) and not all_ids.intersection(choice)
            if n>=2:
                prior=(I if n==2 else BANK)/('round'+str(n-1))/a/'model'
                previous=j(prior/'training_membership.json')
                assert {(r['sample_id'],r['pixel_sha256']) for r in previous}=={(r['sample_id'],r['pixel_sha256']) for r in replay}
                assert j(m/'parent_lineage.json')['parent_perception_identity']['checkpoint_sha256']==ph
                assert j(d/'lineage.json')['selected']==sha(sel)
                if a=='Random':
                    idx=np.random.default_rng(8140+n-1).permutation(len(ids))[:4096];assert sorted(ids[idx])==choice
                else:
                    assert j(sel)['scores']==sha(d/'scores.npz')
                    feature_comparisons[k+'/'+a]=compare(I/k,d)
                    hist=all_ids-{v['sample_id'] for v in replay if v['source_role']=='f0_train'}
                    for f in range(5):
                        mem=j(d/'selector'/f'fold{f}'/'membership.json')
                        assert (set(mem['fit'])|set(mem['calibration']))<=hist and not set(mem['fit']).intersection(mem['calibration'])
                    with np.load(d/'scores.npz') as z:
                        np.testing.assert_array_equal(z['ids'],ids);assert str(z['parent'])==ph
                        p=z['pred'];cut=np.array([.5,.7,.7,.6])[z['group']]
                        ok=np.flatnonzero(p[:,0]<cut);bad=np.flatnonzero(p[:,0]>=cut)
                        ranked=ok[np.lexsort((ids[ok],-p[ok,4]))]
                        if len(ranked)<4096:
                            tail=bad[np.lexsort((ids[bad],p[bad,0]-cut[bad]))];ranked=np.r_[ranked,tail]
                        assert choice==ids[ranked[:4096]].tolist()
            summ=j(ev/'summary.json');assert summ['checkpoint_sha256']==last[a] and summ['parent']==ph
            for name,count in [('confirmation',2160),('mv6_val',1404),('general_validation',1260)]:
                panel=summ['sets'][name];assert panel['rows']==count and panel['manifest_sha256']==old['manifest_hashes'][name] and sha(ev/(name+'.npz'))==panel['frames_sha256']
            assert len(summ['sets']['confirmation']['cells'])==432
            out.append(dict(round=k,arm=a,parent=ph,checkpoint=last[a],membership=sha(m/'training_membership.json'),selection=sha(sel),evaluation=sha(ev/'summary.json')))
    locked(P/'results/final_audit.json',dict(verified_cumulative=len(out),additional_training=8,reused=4,independent_checks=len(aud),feature_comparisons=feature_comparisons,records=out))
    print('verified training lineage, full replay, sealed blind admissions, fixed evaluation and 12 cumulative endpoints')
if __name__=='__main__':main()
