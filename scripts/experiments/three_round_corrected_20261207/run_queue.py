import sys,time
from job import *
from train_arm import train
import bake

def await_path(path):
    while not path.exists():time.sleep(15)
def masks():
    # One cache writer per stage, including when training and feature analysis overlap.
    for k,arm in [('round2','Random'),('round3','Random')]+[(k,a) for k in ('round1','round2','round3') for a in ARM[1:]]:
        if arm!='Random':await_path(ROOT/k/'selection/complete.json')
        sys.argv=['bake.py',k,arm];bake.main()
def learners():
    await_path(ROOT/'round1/Random/model/_SUCCESS')
    for k in ('round1','round2','round3'):
        for arm in ARM:
            if k=='round1' and arm=='Random':continue
            train(k,arm);print('completed optimizer',k,arm,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='masks':masks()
    elif sys.argv[1]=='train':learners()
