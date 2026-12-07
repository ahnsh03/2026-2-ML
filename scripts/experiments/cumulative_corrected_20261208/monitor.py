import json,os,shutil,sys,time,subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parent
B=Path('/mnt/d/MORAI-Experiments/runs/cumulative-corrected-20261208')
def one():
    t=datetime.now(ZoneInfo('Asia/Seoul'))
    st=dict(kst=t.isoformat(timespec='seconds'),disk_gib={drv:round(shutil.disk_usage('/mnt/'+drv).free/2**30,1) for drv in ['c','d']},arms={},reports=[],issues=[])
    for k in ('round2','round3'):
        for a in ('Random','OLS','RF','GP'):
            d=B/k/a;p=d/'model/training_steps.jsonl'
            row=dict(step=None,selected=(d/'selected.sha256').exists(),trained=(d/'model/_SUCCESS').exists(),evaluated=(B/'evaluation'/k/a/'18000/summary.json').exists())
            if p.exists() and p.stat().st_size:
                with p.open('rb') as f:
                    f.seek(max(0,p.stat().st_size-6000))
                    for ln in reversed(f.readlines()):
                        try:row['step']=json.loads(ln)['step'];break
                        except (ValueError,KeyError):pass
            if d.exists() and a!='Random' and not row['selected']:
                row.update(history=len(list((d/'history').glob('*.npz')))*128,inferred=min(20468 if k=='round2' else 20469,len(list((d/'candidate').glob('*.npz')))*64))
            st['arms'][k+'/'+a]=row
            for f in d.glob('*.log'):
                if f.stat().st_size<1:continue
                with f.open('rb') as stream:
                    stream.seek(max(0,f.stat().st_size-1700));tail=stream.read().decode(errors='replace')
                if 'Traceback' in tail and not row['trained']:st['issues'].append([k,a,f.name,tail[-320:]])
        if (B/'post_selection_audit'/k/'report.json').exists():st['reports'].append(k)
    file=ROOT/'results/live.json';tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(st,indent=2));tmp.replace(file);return st,t
def loop():
    prior=None;embargo=None
    while True:
        s,t=one();n=sum(r['evaluated'] for r in s['arms'].values());snapshot=t.hour>=10 and not (ROOT/'snapshot_1000KST/status.json').exists()
        if n!=prior or snapshot or (n==8 and len(s['reports'])!=embargo):
            subprocess.run([sys.executable,str(ROOT/'publish.py')]+(['snapshot'] if snapshot or n==8 else []),check=True)
            prior=n;embargo=len(s['reports'])
        if n==8:return
        time.sleep(30)
if __name__=='__main__':loop()
