"""Wait for a useful change or advancing Korean deadline; no external service is involved."""
import json,sys,time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
p=Path(__file__).parent/'results/live.json';start=time.monotonic();prev=None
def summary():
    d=json.loads(p.read_text());states=d['arms'];return dict(kst=d['kst'],active_steps={k:v['step'] for k,v in states.items() if v['step'] and not v['trained']},sealed=[k for k,v in states.items() if v['selected']],trained=[k for k,v in states.items() if v['trained']],evaluated=[k for k,v in states.items() if v['evaluated']],issues=d['issues'],free=d['disk_gib'],reports=d['reports'])
while True:
    r=summary()
    sig=(tuple(r['sealed']),tuple(r['trained']),tuple(r['evaluated']),tuple(r['reports']),str(r['issues']))
    if sig!=prev or time.monotonic()-start>900:
        print(json.dumps(r),flush=True);prev=sig;start=time.monotonic()
    if len(r['evaluated'])==8:break
    time.sleep(30)
