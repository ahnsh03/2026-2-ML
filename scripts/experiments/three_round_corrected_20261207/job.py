import hashlib
import json
from pathlib import Path
import numpy as np
S=Path('/study')
L=S/'locked'
ROOT=Path('/storage')
PILOT=Path('/pilot')
F0=next(Path('/checkpoints').glob('*_v6*/best_mean.pt'))
ARM=('Random','OLS','RF','GP')
def sha(path):
    with Path(path).open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def rows(path):
    with Path(path).open() as s:return [json.loads(l) for l in s if l.strip()]
def dump(path,content):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.partial');tmp.write_bytes(content);tmp.replace(p)
def save(path,obj):
    dump(path,(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def save_rows(path,data):
    dump(path,b''.join((json.dumps(r,separators=(',',':'))+'\n').encode() for r in data))
def protected_rows(k):
    path=L/(k+'.jsonl')
    assert sha(path)==json.loads((L/'experiment.json').read_text())['manifest_hashes'][k]
    return rows(path)
def admit_path(k,a):return ROOT/k/a/'admissions.jsonl'
def random_ids(k):
    data=protected_rows(k)
    idx=np.random.default_rng(8140+int(k[-1])-1).permutation(len(data))[:4096]
    return sorted(data[i]['sample_id'] for i in idx)
