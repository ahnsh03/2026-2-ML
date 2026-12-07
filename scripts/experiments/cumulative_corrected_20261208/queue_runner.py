"""Schedule training in fixed arm order, with parent-specific inference and evaluation alongside."""
import subprocess,sys,time
from common_run import *
ORDER=[(k,a) for k in ('round2','round3') for a in ARM]
def done(task,k,a):
    if task=='score':return chosen(k,a).with_suffix('.sha256').exists()
    if task=='train':return (folder(k,a)/'model/_SUCCESS').exists()
    return (B/'evaluation'/k/a/'18000/summary.json').exists()
def ready(task,k,a):
    if not (parent(k,a)/'_SUCCESS').exists():return False
    if task=='score':return a!='Random'
    if task=='train':return (a=='Random' or done('score',k,a)) and done('train',*ORDER[ORDER.index((k,a))-1])
    return done('train',k,a)
def run():
    active={};failures={}
    while True:
        for task,(proc,pair,stream) in list(active.items()):
            if proc.poll() is None:continue
            stream.close();del active[task]
            if proc.returncode or not done(task,*pair):
                key=(task,*pair);failures[key]=failures.get(key,0)+1
                msg=(folder(*pair)/(task+'.log')).read_text()[-1800:]
                print('failure',key,proc.returncode,msg,flush=True)
                if failures[key]>=2:raise RuntimeError(str(key))
        if all(done('evaluate',k,a) for k,a in ORDER):return
        for task in ('score','train','evaluate'):
            if task in active:continue
            for k,a in ORDER:
                if (task=='train' and (k,a)==ORDER[0]) or done(task,k,a) or not ready(task,k,a):continue
                d=folder(k,a);d.mkdir(exist_ok=True,parents=True)
                stream=(d/(task+'.log')).open('a')
                p=subprocess.Popen([sys.executable,'-u',str(Path('/cumulative')/(task+'.py')),k,a],stdout=stream,stderr=subprocess.STDOUT)
                active[task]=(p,(k,a),stream);print('started',task,k,a,flush=True);break
        time.sleep(8)
if __name__=='__main__':run()
