"""GP label-acquisition information, kept separate from perception failure."""
import math
import numpy as np


def conditional_label_information(covariance, noise_variance):
    """Information from a noisy label at the last point, after planned labels.

    Covariance is the latent GP posterior on [pending points..., candidate].
    Label values are unnecessary for this variance-only calculation. Pending
    labels are a planning assumption, not already observed ground truth.
    """
    c=np.asarray(covariance,float)
    if (c.ndim!=2 or c.shape[0]!=c.shape[1] or not len(c)
            or not np.isfinite(c).all() or not np.allclose(c,c.T,atol=1e-9)
            or not math.isfinite(noise_variance) or noise_variance<=0):
        raise ValueError('finite symmetric latent covariance and positive label noise required')
    if np.linalg.eigvalsh(c).min() < -1e-8:
        raise ValueError('latent covariance is not positive semidefinite')
    variance=float(c[-1,-1])
    if len(c)>1:
        variance-=float(c[-1,:-1]@np.linalg.solve(c[:-1,:-1]+noise_variance*np.eye(len(c)-1),c[:-1,-1]))
    variance=max(0.,variance)
    return dict(conditional_latent_variance=variance,
                information_gain_nats=.5*math.log1p(variance/noise_variance),
                pending_label_assumption=True)


class PlannedLabelHistory:
    """Discount covariance redundancy among recorded review/audit future-GT anchors."""
    def __init__(self,gp,maximum_pending=16):
        if not 1<=maximum_pending<=64:raise ValueError('bounded pending-label history required')
        self.gp=gp;self.maximum_pending=maximum_pending;self.ids=[];self.points=[]
        self.noise=float(gp.noise_variance*gp.y_scale_[0]**2)
        if not math.isfinite(self.noise) or self.noise<=0:raise ValueError('positive assumed GP residual-noise variance in IoU-squared units required')

    def preview(self,point):
        x=np.asarray(point,float)
        if x.shape!=(self.gp.n_features_in_,)or not np.isfinite(x).all():
            raise ValueError('ordered quality-GP acquisition inputs differ')
        points=np.vstack(self.points+[x])
        c=self.gp.posterior_covariance(points)
        result=conditional_label_information(c,self.noise)
        result.update(quality_latent_sd=math.sqrt(max(0.,float(c[-1,-1]))),
                      pending_audit_labels=len(self.points),label_noise_variance=self.noise)
        return result

    def commit(self,source_id,point):
        if source_id in self.ids:return False
        self.ids.append(source_id);self.points.append(np.asarray(point,float).copy())
        self.ids=self.ids[-self.maximum_pending:];self.points=self.points[-self.maximum_pending:]
        return True


class AuditTrigger:
    """Independent, quota-limited GT request. It never declares a failure."""
    def __init__(self,policy):
        self.threshold=float(policy['information_gain_threshold_nats'])
        self.cooldown=float(policy.get('cooldown_seconds',60))
        self.period=float(policy.get('quota_period_seconds',600))
        self.limit=policy.get('maximum_requests_per_period',4)
        self.required=policy.get('consecutive_frames',2)
        if (not all(math.isfinite(x)for x in [self.threshold,self.cooldown,self.period])
                or self.threshold<0 or self.cooldown<=0 or self.period<=0
                or type(self.limit)is not int or self.limit<1
                or type(self.required)is not int or self.required<1):
            raise ValueError('invalid GT-audit trigger limits')
        self.events=[];self.hits=0;self.last_id=None;self.last_time=None

    def offer(self,source_id,information,elapsed):
        if not math.isfinite(information)or information<0 or not math.isfinite(elapsed):
            raise ValueError('finite nonnegative acquisition information required')
        if source_id==self.last_id:return False
        if self.last_time is not None and (elapsed<=self.last_time or elapsed-self.last_time>3):self.hits=0
        self.last_id=source_id;self.last_time=elapsed
        self.events=[t for t in self.events if elapsed-t<self.period]
        self.hits=self.hits+1 if information>=self.threshold else 0
        return (self.hits>=self.required and len(self.events)<self.limit
                and(not self.events or elapsed-self.events[-1]>=self.cooldown))

    def recorded(self,elapsed):
        self.events.append(elapsed);self.hits=0
