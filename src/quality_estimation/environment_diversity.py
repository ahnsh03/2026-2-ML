"""RF-first diversity selection without labels or environment ground truth."""
import numpy as np


def rf_diversity_select(ids,scores,clusters,budget,*,seed=281128,diversity_fraction=.2,
                        audit_fraction=.1,candidate_multiplier=3):
    ids=np.asarray(ids);scores=np.asarray(scores,float)
    if (ids.ndim!=1 or scores.shape!=ids.shape or len(set(ids.tolist()))!=len(ids)
            or not np.isfinite(scores).all() or type(budget)is not int or not 0<=budget<=len(ids)
            or not 0<=diversity_fraction<=1 or not 0<=audit_fraction<=1 or candidate_multiplier<1):
        raise ValueError('invalid RF diversity inputs')
    groups=np.zeros(len(ids),int)if clusters is None else np.asarray(clusters)
    if groups.shape!=ids.shape or groups.dtype.kind not in 'iu':
        raise ValueError('integer cluster assignments required')
    audit=int(np.floor(budget*audit_fraction));priority=budget-audit
    diverse=0 if clusters is None else int(np.floor(priority*diversity_fraction))
    core=priority-diverse;order=np.lexsort((ids,-scores))
    chosen=order[:core].tolist();pool=order[:min(len(ids),int(np.ceil(priority*candidate_multiplier)))].tolist()
    used=set(chosen);counts={int(g):int(np.sum(groups[chosen]==g))for g in np.unique(groups)}
    for _ in range(diverse):
        available=[i for i in pool if i not in used]
        if not available:raise ValueError('RF candidate pool cannot fill diversity quota')
        lowest=min(counts[int(groups[i])]for i in available)
        # available retains the original score/ID order, so cluster-number changes have no effect.
        pick=next(i for i in available if counts[int(groups[i])]==lowest)
        chosen.append(pick);used.add(pick);counts[int(groups[pick])]+=1
    remaining=np.array([i for i in range(len(ids))if i not in used],int)
    audit_indices=np.random.default_rng(seed).choice(remaining,audit,replace=False)if audit else np.array([],int)
    chosen+=audit_indices.tolist()
    assert len(chosen)==len(set(chosen))==budget
    return np.asarray(chosen,int),dict(rf_priority_slots=core,diversity_slots=diverse,audit_slots=audit,
        candidate_pool=pool,reasons=['rf_priority']*core+['rf_candidate_cluster_diversity']*diverse+['random_audit']*audit,
        candidate_pool_size=len(pool),uses_GT=False)


def nearest_representatives(ids,labels,distances,k=16,count=3):
    ids=np.asarray(ids);labels=np.asarray(labels);distances=np.asarray(distances)
    if distances.shape!=(len(ids),k)or labels.shape!=ids.shape or not np.isfinite(distances).all():
        raise ValueError('finite aligned representative distances required')
    result={}
    for group in range(k):
        members=np.flatnonzero(labels==group)
        order=members[np.lexsort((ids[members],distances[members,group]))]
        result[str(group)]=order[:count].tolist()
    return result
