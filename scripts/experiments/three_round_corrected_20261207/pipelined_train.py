"""Verify the next arm on CPU while the preceding arm trains. All 18k optimization loops run serially."""
import argparse
import os
import subprocess
import sys
import time
from quality_estimation.adaptation_cache import CachedAdaptationSamples
from job import *
from train_arm import train as fallback_train

ORDER=[(k,a) for k in ('round1','round2','round3') for a in ARM]
def run_path(pair):return ROOT/pair[0]/pair[1]/'model'
def successful(pair):
    p=run_path(pair)
    if not (p/'_SUCCESS').is_file():return False
    assert (p/'_SUCCESS').read_text().strip()==sha(p/'run.json')
    rec=json.loads((p/'run.json').read_text())
    assert rec['arm']==pair[1] and rec['steps']==18000 and sha(p/'checkpoint.pt')==rec['artifact_sha256']['checkpoint.pt']
    return True
def verify_code():
    spec=json.loads((L/'sources.json').read_text())
    for name,digest in spec['files'].items():
        p=PILOT/name[6:] if name.startswith('pilot/') else Path('/repo')/name
        assert sha(p)==digest,name
def single(k,arm):
    import torch
    import quality_estimation.retrain_streaming as trainer
    pair=(k,arm);prior=ORDER[ORDER.index(pair)-1];output=run_path(pair)
    if successful(pair):return
    admission=admit_path(k,arm);receipt=admission.with_suffix('.receipt.json')
    while not receipt.is_file():time.sleep(5)
    spec=json.loads(receipt.read_text())
    inputs=(admission,L/'mv6_train.jsonl',L/'train_protocol.json')
    before=[sha(p) for p in inputs];assert before[0]==spec['manifest_sha256']
    verify_code()
    new,old=rows(admission),protected_rows('mv6_train');ordered=new+old
    assert len(new)==4096 and len(old)==26001 and len({r['pixel_sha256'] for r in ordered})==30097
    assert not torch.cuda.is_initialized()
    began=time.monotonic()
    dataset=CachedAdaptationSamples(None,ordered,verify=True,archive_root=ROOT)
    assert not torch.cuda.is_initialized()
    save(output.parent/'prefetch.json',dict(verified_rows=len(ordered),verified_seconds=time.monotonic()-began,input_sha256=before,source_loader_sha256=sha(Path('/repo/src/quality_estimation/adaptation_cache.py')),prior=list(prior),note='Full official SHA-256 verification in this process, before acquiring the GPU. Same already verified dataset instance is handed to the official loader.'))
    while not successful(prior):time.sleep(5)
    verify_code();assert [sha(p) for p in inputs]==before
    # Hand the exact verified native dataset to the unmodified training entry point.
    # Its normal membership, initial checkpoint, sampler and optimizer checks still run.
    calls=[]
    def prepared(cache,records,*,verify,archive_root):
        assert not calls and cache is None and verify is True and Path(archive_root)==ROOT and records==ordered
        calls.append(True)
        return dataset
    trainer.CachedAdaptationSamples=prepared
    args=['retrain_streaming','--arm',arm,'--protocol',str(inputs[2]),'--new-manifest',str(admission),'--replay-manifest',str(inputs[1]),'--archive-root',str(ROOT),'--output-dir',str(output),'--checkpoint',str(F0)]
    if (output/'latest.pt').exists():args+=['--resume']
    elif output.exists():output.rename(output.with_name('interrupted-before-first-save-'+str(time.time_ns())))
    sys.argv=args;print(' '.join(args),flush=True)
    trainer.main();assert calls==[True] and successful(pair)
def worker(p):
    log=run_path(p).parent/'training.log';log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a') as stream:
        return subprocess.Popen([sys.executable,'-u',__file__,'--worker',*p],stdout=stream,stderr=subprocess.STDOUT)
def main():
    pending=[p for p in ORDER[1:] if not successful(p)]
    active={};attempts={}
    while pending or active:
        for pair,proc in list(active.items()):
            if proc.poll() is None:continue
            del active[pair]
            if proc.returncode or not successful(pair):
                log=run_path(pair).parent/'training.log'
                print('worker failure',pair,log.read_text()[-1700:],flush=True)
                attempts[pair]=attempts.get(pair,0)+1
                if attempts[pair]>=2:raise RuntimeError(f'worker failed twice: {pair}')
                active[pair]=worker(pair)
        if pending:
            pair=pending[0];prev=ORDER[ORDER.index(pair)-1]
            if (successful(prev) or (run_path(prev)/'run.json').exists()) and len(active)<2:
                active[pair]=worker(pair);pending.pop(0);print('started independent verification',pair,flush=True)
        time.sleep(5)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',nargs=2);args=parser.parse_args()
    if args.worker:single(*args.worker)
    else:main()
