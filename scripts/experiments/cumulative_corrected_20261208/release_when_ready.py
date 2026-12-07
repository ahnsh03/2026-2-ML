"""Wait for required evaluations, then verify and copy the release; 10:00 snapshot runs independently."""
import os,sys,time,subprocess
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
p=Path(__file__).resolve().parent
disk=Path('/mnt/d/MORAI-Experiments/runs/cumulative-corrected-20261208')
while True:
    ev=len(list((disk/'evaluation').glob('round*/*/18000/summary.json')))
    after=len(list((disk/'post_selection_audit').glob('round*/report.json')))
    t=datetime.now(ZoneInfo('Asia/Seoul'))
    if ev==8 and (p/'snapshot_1000KST/status.json').exists() and (after==2 or (t.hour,t.minute)>=(10,50)):
        subprocess.run([sys.executable,str(p/'finalize.py'),'--mirror'],check=True)
        break
    time.sleep(30)
