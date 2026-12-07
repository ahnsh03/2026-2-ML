import json
from pathlib import Path
from job import ARM,L,ROOT,save,save_rows,sha,rows,protected_rows,random_ids
B=Path('/bank')
def folder(k,a):return B/k/a
def reference(k,a):return (ROOT if k=='round1' else B)/k/a
def parent(k,a):return reference('round'+str(int(k[-1])-1),a)/'model'
def chosen(k,a):return folder(k,a)/'selected.json'
def selection(k,a):
    path=chosen(k,a)
    assert (path.with_suffix('.sha256')).read_text().strip()==sha(path)
    info=json.loads(path.read_text());assert len(set(info['ids']))==4096 and info['parent']==sha(parent(k,a)/'checkpoint.pt') and info['candidate_manifest']==sha(L/(k+'.jsonl'))
    return info
def freeze(k,a,ids,**extra):
    assert len(ids)==len(set(ids))==4096
    p=chosen(k,a)
    spec=dict(ids=list(ids),parent=sha(parent(k,a)/'checkpoint.pt'),candidate_manifest=sha(L/(k+'.jsonl')),policy=sha(Path('/cumulative/locked/experiment.json')),**extra)
    if p.exists():assert json.loads(p.read_text())==spec
    else:save(p,spec)
    p.with_suffix('.sha256').write_text(sha(p)+'\n')
def historical(k,a):
    data=[]
    for i in range(1,int(k[-1])):
        r='round'+str(i);p=reference(r,a)/'admissions.jsonl';before=reference(r,a)/'model/run.json'
        assert sha(p)==json.loads(before.read_text())['artifact_sha256']['new_manifest.jsonl']
        data+=rows(p)
    assert len({r['sample_id'] for r in data})==len(data)==(int(k[-1])-1)*4096
    return data
