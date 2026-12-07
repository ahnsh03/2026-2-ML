"""Check that all group/static values remain fixed while the own-parent head columns are refreshed."""
from pathlib import Path
import json,numpy as np
def compare(source,dest):
    def read_columns(path,keys):
        chunks={k:[] for k in keys}
        for f in sorted(path.glob('*.npz')):
            with np.load(f) as z:
                for k in keys:chunks[k].append(z[k])
        return {k:np.concatenate(v) for k,v in chunks.items()}
    v=read_columns(source/'features',('ids','x','env'))
    q=read_columns(dest/'candidate',('ids','x','env'))
    for k in ['ids','env']:np.testing.assert_array_equal(q[k],v[k])
    np.testing.assert_array_equal(q['x'][:,:10],v['x'][:,:10])
    with np.load(source/'selection/scores.npz') as z,np.load(dest/'scores.npz') as s:
        np.testing.assert_array_equal(z['ids'],s['ids']);np.testing.assert_array_equal(z['group'],s['group'])
    changes=np.any(v['x'][:,10:]!=q['x'][:,10:],axis=1)
    assert changes.any() and q['x'].shape==(len(changes),28)
    return dict(rows=len(changes),fixed_rgb_equal_all=True,environment_group_equal_all=True,recomputed_dynamic_columns=18,dynamic_changed_rows=int(changes.sum()),per_column_changed_rows=(v['x'][:,10:]!=q['x'][:,10:]).sum(0).tolist())
if __name__=='__main__':
    import sys
    k,a=sys.argv[1:];base=Path('/mnt/d/MORAI-Experiments/runs')
    print(compare(base/'three-round-corrected-20261207'/k,base/'cumulative-corrected-20261208'/k/a))
