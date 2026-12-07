import sys,time
from concurrent.futures import ThreadPoolExecutor
from common_run import *
from quality_estimation.adaptation_cache import prepare_one
from quality_estimation.perception_identity import identity_from_adaptation
import cv2
def admit(k,a):
    d=folder(k,a);d.mkdir(parents=True,exist_ok=True)
    if a=='Random':freeze(k,a,random_ids(k),rule='fixed independent random seed')
    ids=sorted(selection(k,a)['ids']);path=d/'admissions.jsonl'
    if path.exists():
        assert [r['sample_id'] for r in rows(path)]==ids and sha(path)==path.with_suffix('.sha256').read_text().strip()
        return path
    source={r['sample_id']:r for r in protected_rows(k)}
    existing={}
    for arm in ARM:
        p=ROOT/k/arm/'admissions.jsonl';assert sha(p)==json.loads((ROOT/k/arm/'model/run.json').read_text())['artifact_sha256']['new_manifest.jsonl']
        existing.update({r['sample_id']:r for r in rows(p)})
    cache=B/'cumulative-cache';cv2.setNumThreads(1)
    def one(key):
        expected=source[key]
        if key in existing:
            r=existing[key];assert r['expected_sha256']==expected['expected_sha256'] and r['pixel_sha256']==expected['expected_pixel_sha256']
        else:
            r=prepare_one(Path('/'),expected,cache)
            r['archive_cache']={n:'cumulative-cache/'+r['cache_relative']+'/'+n for n in ('input_rgb.png','targets.png','native_marking.png','receipt.json')}
            assert r['pixel_sha256']==expected['expected_pixel_sha256']
        return r
    with ThreadPoolExecutor(6) as pool:save_rows(path,list(pool.map(one,ids)))
    path.with_suffix('.sha256').write_text(sha(path)+'\n')
    return path
def train(k,a):
    par=parent(k,a);d=folder(k,a);out=d/'model'
    ident=identity_from_adaptation(par)
    assert json.loads((par/'run.json').read_text())['arm']==a
    if (out/'_SUCCESS').exists():
        new=identity_from_adaptation(out);assert json.loads((out/'run.json').read_text())['parent_perception_identity']==ident
        return
    admitted=admit(k,a)
    old=protected_rows('mv6_train')+[dict(r,source_role='previously_admitted') for r in historical(k,a)]
    prot=json.loads((L/'train_protocol.json').read_text());prot['parent_perception_identity']=ident
    save(d/'protocol.json',prot);save_rows(d/'replay.jsonl',old)
    save(d/'lineage.json',dict(parent_path=str(par),parent=ident,policy=sha(Path('/cumulative/locked/experiment.json')),selected=sha(chosen(k,a)),new=sha(admitted),replay=sha(d/'replay.jsonl'),history=len(old)-26001))
    args=['retrain_streaming','--arm',a,'--protocol',str(d/'protocol.json'),'--parent-adaptation-run',str(par),'--new-manifest',str(admitted),'--replay-manifest',str(d/'replay.jsonl'),'--archive-root',str(B),'--output-dir',str(out)]
    if (out/'latest.pt').exists():args+=['--resume']
    elif out.exists():out.rename(d/('interrupted-before-first-save-'+str(time.time_ns())))
    print(k,a,'training',len(old),ident['checkpoint_sha256'],flush=True)
    from quality_estimation import retrain_streaming
    sys.argv=args;retrain_streaming.main()
    run=json.loads((out/'run.json').read_text())
    assert run['training_start_checkpoint_sha256']==ident['checkpoint_sha256'] and run['steps']==18000 and run['cumulative_membership']['parent_membership_preserved']
    identity_from_adaptation(out)
if __name__=='__main__':train(*sys.argv[1:])
