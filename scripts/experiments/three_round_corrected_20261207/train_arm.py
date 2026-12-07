"""Run one paired arm from m-v6, retaining checkpoints, input hashes, logs and recoverable failures."""
import sys
import subprocess
import time
from job import *

def train(k,arm):
    start=time.time()
    path=admit_path(k,arm)
    while not path.with_suffix('.receipt.json').is_file():
        if time.time()-start>10800:raise TimeoutError(f'awaiting {path}')
        time.sleep(10)
    receipt=json.loads(path.with_suffix('.receipt.json').read_text());assert sha(path)==receipt['manifest_sha256']
    out=ROOT/k/arm/'model';log=out.parent/'training.log'
    args=[sys.executable,'-u','-m','quality_estimation.retrain_streaming','--arm',arm,'--protocol',str(L/'train_protocol.json'),'--new-manifest',str(path),'--replay-manifest',str(L/'mv6_train.jsonl'),'--archive-root',str(ROOT),'--output-dir',str(out),'--checkpoint',str(F0)]
    def complete():
        if not (out/'_SUCCESS').is_file():return False
        assert (out/'_SUCCESS').read_text().strip()==sha(out/'run.json')
        r=json.loads((out/'run.json').read_text())
        assert r['arm']==arm and r['steps']==18000 and r['new_rows']==4096 and r['replay_rows']==26001
        assert r['initial_checkpoint_sha256']==sha(F0) and r['protocol_sha256']==sha(L/'train_protocol.json')
        assert r['artifact_sha256']['new_manifest.jsonl']==sha(path) and r['artifact_sha256']['replay_manifest.jsonl']==sha(L/'mv6_train.jsonl')
        for f in ('checkpoint.pt','milestones/step_010000.pt'):
            assert sha(out/f)==r['artifact_sha256'][f]
        return True
    for attempt in range(3):
        if complete():return
        resume=[]
        if (out/'latest.pt').exists():resume=['--resume']
        elif out.exists():
            out.rename(out.with_name('interrupted-before-first-save-'+str(time.time_ns())))
        with log.open('a') as f:
            print(' '.join(args+resume),file=f,flush=True)
            result=subprocess.run(args+resume,stdout=f,stderr=subprocess.STDOUT)
        if result.returncode==0 and complete():return
        print('attempt failed',k,arm,attempt,result.returncode,flush=True)
        if not (out/'latest.pt').exists():raise RuntimeError(log.read_text()[-1800:])
    raise RuntimeError(log.read_text()[-1800:])
if __name__=='__main__':train(*sys.argv[1:])
