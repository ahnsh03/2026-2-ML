"""Uncalibrated quality diagnostics for paired GP environment-input studies."""
import numpy as np
from scipy.stats import spearmanr


def quality_metrics(truth,mean,sd,sites):
    truth=np.asarray(truth);mean=np.asarray(mean);sd=np.asarray(sd);sites=np.asarray(sites)
    valid=np.isfinite(truth)
    if not np.isfinite(mean).all()or not np.isfinite(sd).all()or(sd<0).any():
        raise ValueError('finite means and nonnegative observation SD required')
    q=np.clip(mean,0,1);error=abs(q-truth)
    radius=1.6448536269514722*sd
    lo=np.clip(mean-radius,0,1);hi=np.clip(mean+radius,0,1)
    covered=(truth>=lo)&(truth<=hi)
    groups={str(g):dict(rows=int(((sites==g)&valid).sum()),
        mae=float(error[(sites==g)&valid].mean()),
        coverage=float(covered[(sites==g)&valid].mean()))for g in np.unique(sites[valid])}
    corr=float(spearmanr(sd[valid],error[valid]).statistic)if np.ptp(sd[valid])>0 and np.ptp(error[valid])>0 else None
    return dict(rows=int(valid.sum()),mae=float(error[valid].mean()),
                macro_mae=float(np.mean([v['mae']for v in groups.values()])),
                gaussian90_coverage=float(covered[valid].mean()),
                gaussian90_macro_coverage=float(np.mean([v['coverage']for v in groups.values()])),
                gaussian90_width=float((hi-lo)[valid].mean()),
                sd_error_spearman=corr,by_site=groups)
