"""Update compact progress from verified receipts; archive loss/retry details in each arm."""
from datetime import datetime
import json,os,shutil,time
from pathlib import Path
from report import main as report
from audit import main as audit
from preflight import STUDY
R=Path('/mnt/d/MORAI-Experiments/runs/three-round-corrected-20261207')
def snapshot():
    data={'kst':datetime.now().astimezone().isoformat(timespec='seconds'),'free_gib':{k:round(shutil.disk_usage('/mnt/'+k).free/(2**30),1) for k in ('c','d')}}
    data['features']={};data['admissions']={};data['selectors']=[];data['training']={};data['evaluations']=[]
    for label in ['round1','round2','round3']:
        root=R/label
        parts=sorted((root/'features').glob('*.npz'))
        data['features'][label]='complete' if (root/'features/complete.json').is_file() else int(parts[-1].stem)+256 if parts else 0
        if (root/'selection/complete.json').exists():data['selectors'].append(label)
        data['admissions'][label]=sorted(p.parent.name for p in root.glob('*/admissions.receipt.json'))
        for p in root.glob('*/training.log'):
            m=p.parent/'model';key=label+'/'+p.parent.name
            if (m/'_SUCCESS').exists():data['training'][key]='complete';continue
            lines=p.read_text(errors='replace').strip().splitlines()
            if not lines:continue
            line=lines[-1]
            data['training'][key]='verifying tensors' if line.startswith('/opt/') else line[:220]
    data['evaluations']=['/'.join(p.parts[-4:-1]) for p in sorted((R/'evaluation').glob('*/*/*/summary.json'))]
    return data
def loop():
    prev=None
    while True:
        d=snapshot();sig=(tuple(x for x,val in d['training'].items() if val=='complete'),tuple(d['selectors']),tuple(d['evaluations']))
        if sig!=prev:
            report(False);prev=sig
        if 'parent/m-v6/0' in d['evaluations'] and not (STUDY/'results/corrected_targets_parity.json').exists():
            audit()
        path=STUDY/'results/progress.json';tmp=path.with_suffix('.partial')
        tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(path)
        if len(d['evaluations'])==25 and len(sig[0])==12:report(True);break
        time.sleep(45)
if __name__=='__main__':loop()
