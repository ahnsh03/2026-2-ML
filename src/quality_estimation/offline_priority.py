"""Offline legacy-GP/component-FP priority and separately registered evaluation.

This module does not provide an online recording score. Models, target labels,
ranking, and a recording operating point have distinct meanings.
"""
from pathlib import Path
import json,math
import numpy as np
from common.bridge import sha256_file
from .support_aware_review import SupportAwareReview
from .spatial_gp import SpatialQualityGP
from .spatial_identity import validate_model_perception
from .component_quality import FEATURES,aggregate_component_GP
from .scene_environment import SceneEnvironment
from .conditioned_review import conditioned_review_score


def combine_priority(legacy_normalized,component_ratio,weight=.75):
    legacy,component=np.asarray(legacy_normalized,float),np.asarray(component_ratio,float)
    if (legacy.ndim!=1 or component.shape!=legacy.shape or
            not np.isfinite(legacy).all()or not np.isfinite(component).all()or
            weight not in [.2,.35,.5,.75,1.]):
        raise ValueError('finite aligned offline scores and registered FP weight required')
    return np.maximum(legacy,weight*component)


def macro_recall(metrics):
    values=[metrics['near_fn_recall'],metrics['near_fp_recall']]
    return None if any(x is None for x in values)else float(np.mean(values))


def oracle_macro_ceiling(target,window=100,fraction=.1):
    """Optimistic same-window GT bound, for evaluation only; ignores audit cost."""
    fn=np.asarray(target['near']['false_negative'],bool)
    fp=np.asarray(target['near']['false_positive'],bool)
    if fn.ndim!=1 or fp.shape!=fn.shape or not fn.any()or not fp.any():
        raise ValueError('both aligned error types required for a macro oracle')
    if window!=100 or fraction!=.1:raise ValueError('registered window/budget required')
    value=.5*(fn/fn.sum()+fp/fp.sum());total=0.
    for start in range(0,len(value),window):
        block=value[start:start+window];budget=math.ceil(len(block)*fraction)
        total+=float(np.sort(block)[-budget:].sum())
    return total


def judge_balanced(candidate,baseline,target,gates):
    """Same budget, visible-FN/raw-FP retention, and a fixed macro gain.

    Headroom is diagnostic: an unattainable registered improvement is reported
    as inconclusive resolution, never changed into acceptance after evaluation.
    """
    a=candidate['fixed_budget'];b=baseline['fixed_budget'];m=a['overall'];old=b['overall']
    counts={name:int(np.asarray(target['near'][name]).sum())for name in ['false_negative','false_positive']}
    after,before=macro_recall(m),macro_recall(old)
    if after is None or before is None:
        return dict(accepted=False,failed_gates=['undefined_error_type_metric'])
    ceiling=oracle_macro_ceiling(target);headroom=max(0.,ceiling-before)
    checks=[(m['selected']==old['selected'],'same_selection_budget'),
        (m['critical_errors']>=gates['minimum_critical'],'critical_support'),
        (min(counts.values())>=gates['minimum_each_error_type'],'error_type_support'),
        (headroom+1e-12>=gates['minimum_macro_gain'],'registered_gain_has_oracle_headroom'),
        (after-before+1e-12>=gates['minimum_macro_gain'],'macro_FN_FP_gain'),
        (m['critical_recall']+1e-12>=old['critical_recall']-gates['maximum_union_recall_drop'],'union_retention'),
        (m['near_fn_recall']+1e-12>=old['near_fn_recall']-gates['maximum_visible_FN_recall_drop'],'visible_FN_retention'),
        (after+1e-12>=gates['minimum_random_enrichment']*.1,'random_macro_enrichment')]
    for name in ['night','day','junction']:
        checks.extend([(a[name]['review_normals']>=gates['minimum_group_normals'],name+'_normal_support'),
            (a[name]['normal_false_request_rate']is not None and
             a[name]['normal_false_request_rate']<=gates['maximum_group_normal_selection']+1e-12,
             name+'_normal_selection')])
    fp=candidate['raw_fixed_budget']['overall']['near_fp_recall']
    oldfp=baseline['raw_fixed_budget']['overall']['near_fp_recall']
    if fp is None or oldfp is None:checks.append((False,'raw_FP_support'))
    else:checks.append((fp+1e-12>=oldfp-gates['maximum_raw_FP_recall_drop'],'raw_FP_retention'))
    failed=[name for passed,name in checks if not passed]
    return dict(accepted=not failed,failed_gates=failed,macro_recall=after,baseline_macro=before,
        macro_gain=after-before,oracle_macro_ceiling=ceiling,remaining_oracle_headroom=headroom,
        required_macro_gain=gates['minimum_macro_gain'],type_counts=counts,
        oracle_ignores_audit_cost=True,online_eligibility_assessed=False)


class OfflineReviewPriority:
    """Pinned deployed GP prior plus all-GT component FP, with no GT input."""
    def __init__(self,bundle,repository_root=None):
        self.root=Path(bundle).resolve();self.spec=json.loads((self.root/'bundle_manifest.json').read_text())
        if (self.spec.get('version')!='offline-review-priority-bundle-1'or
                self.spec.get('candidate_use')!='offline_only'):
            raise ValueError('offline priority cannot be an online runtime bundle')
        repo=Path(repository_root)if repository_root else Path(__file__).resolve().parents[2]
        base=(repo/self.spec['base_bundle_repository_path']).resolve();base.relative_to(repo.resolve())
        if sha256_file(base/'bundle_manifest.json')!=self.spec['base_bundle_manifest_sha256']:
            raise ValueError('fixed legacy review bundle changed')
        self.base=SupportAwareReview(base);self.identity=self.base.identity;self.profile=self.base.profile
        if self.spec['perception_identity']!=self.identity:raise ValueError('priority NN identity differs')
        self.verify_unchanged();self.columns=self.base.columns;self.quality_columns=self.base.quality_columns
        self.component=SpatialQualityGP.load(self.root/'component_FP_model.npz')
        validate_model_perception(self.component,self.base.spec)
        if (self.component.feature_names_.tolist()!=list(FEATURES)or
                self.component.target_names_.tolist()!=['near_component_unmatched_prediction_fraction_r1']or
                str(self.component.profile_version_)!=self.profile.version or
                str(self.component.regions_sha256_)!=self.profile.regions_sha256):
            raise ValueError('component model feature/target/geometry differs')
        self.environment=SceneEnvironment(self.root/'environment')
        self.policy=json.loads((self.root/'policy.json').read_text())
        if (self.policy['version']!='offline-review-priority-policy-1'or
                self.policy['candidate_use']!='offline_only'or self.policy['mode']!='legacy_FP_max'or
                self.policy['FP_weight']not in [.2,.35,.5,.75,1.]or self.policy['component_LCB_beta']!=0 or
                self.policy['base_entry_score']<=0):raise ValueError('unknown frozen offline priority policy')
        event=(repo/self.spec['base_event_policy_repository_path']).resolve();event.relative_to(repo.resolve())
        reference=json.loads(event.read_text())
        if (sha256_file(event)!=self.spec['base_event_policy_sha256']or
                reference['bundle_manifest_sha256']!=self.spec['base_bundle_manifest_sha256']or
                reference['entry_score']!=self.policy['base_entry_score']):
            raise ValueError('legacy normalization differs from the fixed deployed policy')
        gate=self.policy['component_gate']
        if gate['near_override']or min([gate['global_entry_score']]+[
                v['entry_score']for v in gate['groups'].values()])<.2:
            raise ValueError('explicit component FP floor/gate required')
        if self.environment.columns!=self.base.environment.columns:
            raise ValueError('old/new RGB descriptor input order differs')

    def verify_unchanged(self):
        required={'component_FP_model.npz','policy.json',*['environment/'+name for name in [
            'environment_manifest.json','weather.npz','lighting.npz','presence.npz','centers.npz','transforms.npz']]}
        if not required.issubset(self.spec['artifact_sha256']):raise ValueError('incomplete offline priority artifacts')
        for name,digest in self.spec['artifact_sha256'].items():
            path=(self.root/name).resolve();path.relative_to(self.root)
            if sha256_file(path)!=digest:raise ValueError('offline priority artifact changed: '+name)

    def predict(self,vectors,environment_vectors,*,components):
        x=np.asarray(vectors,float);features=np.asarray(components['X']);areas=np.asarray(components['areas'])
        offsets=np.asarray(components['offsets'])
        if (x.ndim!=2 or x.shape[1]!=len(self.columns)or not np.isfinite(x).all()or
                features.ndim!=2 or features.shape[1]!=len(FEATURES)or not np.isfinite(features).all()or
                len(environment_vectors)!=len(x)or areas.shape!=(len(features),)or
                offsets.dtype.kind not in 'iu'or offsets.shape!=(len(x)+1,)or offsets[0]!=0 or
                offsets[-1]!=len(features)or(np.diff(offsets)<0).any()or(np.diff(offsets)>64).any()):
            raise ValueError('aligned bounded GT-free priority inputs required')
        base=self.base.predict(x,environment_vectors);env=self.environment.predict(environment_vectors)
        mean=[];sd=[];supported=[]
        for a,b in zip(offsets[:-1],offsets[1:]):
            result=aggregate_component_GP(self.component,features[a:b],areas[a:b],uncertainty=True)
            mean.append(result['raw_FP_fraction_mean']);sd.append(result['FP_fraction_latent_sd']);supported.append(result['supported'])
        mean=np.asarray(mean);supported=np.asarray(supported);fp=np.where(supported,mean,0)
        adjusted=conditioned_review_score(fp,fp,env,self.policy['component_gate'])
        legacy=base['review_score']/self.policy['base_entry_score']
        return dict(estimated_iou=base['estimated_iou'],ranking_score=combine_priority(
                legacy,adjusted['normalized_review_score'],self.policy['FP_weight']),
            legacy_normalized_score=legacy,component_FP_ratio=adjusted['normalized_review_score'],
            component_FP_fraction_mean=mean,component_FP_latent_sd=np.asarray(sd),
            component_FP_supported=supported,contextual_reference_used=adjusted['used_group_reference'],
            score_is_probability=np.zeros(len(x),bool),online_trigger_validated=np.zeros(len(x),bool),**env)
