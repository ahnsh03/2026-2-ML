from importlib.util import spec_from_file_location,module_from_spec
from common_run import *
from extract import load_target_model,deterministic
from quality_estimation.perception_identity import identity_from_adaptation
spec=spec_from_file_location('independent_eval','/study/evaluate.py');ev=module_from_spec(spec);spec.loader.exec_module(ev)
def evaluate(k,a):
    deterministic();mod=folder(k,a)/'model';weight=identity_from_adaptation(mod)['checkpoint_sha256']
    run=json.loads((mod/'run.json').read_text());prev=parent(k,a);ph=sha(prev/'checkpoint.pt')
    assert run['training_start_checkpoint_sha256']==ph and run['steps']==18000 and run['arm']==a
    train={r['pixel_sha256'] for r in json.loads((mod/'training_membership.json').read_text())}
    ref={s:protected_rows(s) for s in ev.SETS}
    assert all(train.isdisjoint(r.get('expected_pixel_sha256',r.get('pixel_sha256')) for r in rs) for rs in ref.values())
    out=B/'evaluation'/k/a/'18000';out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():
        data=json.loads((out/'summary.json').read_text())
        assert data['checkpoint_sha256']==weight and all(sha(out/(k+'.npz'))==v['frames_sha256'] for k,v in data['sets'].items())
        return
    m=load_target_model(mod/'checkpoint.pt','cuda',weights='model');m.model.eval()
    data=dict(round=k,arm=a,step=18000,parent=ph,checkpoint_sha256=weight,sets={})
    for s in ('confirmation','mv6_val','general_validation'):
        ev.measure(s,m,weight,out,ref[s]);f=out/(s+'.npz')
        data['sets'][s]=dict(**ev.summarize(s,f,ref[s]),frames_sha256=sha(f),manifest_sha256=sha(L/(s+'.jsonl')))
    assert len(data['sets']['confirmation']['cells'])==432
    save(out/'summary.json',data);print('evaluated',k,a,flush=True)
if __name__=='__main__':
    import sys
    evaluate(*sys.argv[1:])
