"""GT-free component review inference, restricted to offline review selection.

Image FN and component FP have separate normal-Cal gates. The latent component
covariance is propagated exactly; its lower bound is not a failure probability.
"""
from pathlib import Path
import json
import numpy as np
from common.bridge import sha256_file
from .component_quality import aggregate_component_GP,FEATURES
from .conditioned_review import conditioned_review_score
from .coherent_visibility import definition
from .visibility_targets import visibility_definition_sha256
from .scene_environment import SceneEnvironment
from .spatial_gp import SpatialQualityGP
from .spatial_features import SpatialProfile
from .spatial_identity import validate_model_perception
from .perception_identity import validate_identity


def FN_definition(mode):
    if mode not in ['binary_events','continuous_severity']:raise ValueError('unknown component FN target mode')
    return dict(version='coherent-component-FN-submodel-1',parent_review_target=definition(16),
        target_mode=mode,error_target_names=['near_coherent_FN','far_coherent_FN','offroad_FP'],
        eligibility='Known near FN support; unknown FN excluded even with known near FP',
        scope='FN submodel only; separate all-GT component FP model completes offline review')


def FN_targets(pack):
    from .review_target_registry import targets_for_pack
    target=targets_for_pack(pack,'coherent_contrast02_band16_r1')
    stats=pack['stats_coherent_contrast02_band16_r1'];fractions=[]
    for regions in [[6,7],[4,5]]:
        gt,hit=stats[:,regions,:2].sum(1).T
        fractions.append(np.divide(gt-hit,gt,out=np.zeros(len(gt)),where=gt>=50))
    return dict(error_targets=np.column_stack([target['near']['false_negative'],
            target['far']['false_negative'],target['offroad']['false_positive']]).astype(float),
        severity=np.column_stack(fractions+[target['offroad']['fp_severity']]),
        training_eligible=target['near_FN_known'])


class ComponentReview:
    """No GT/metadata arguments and no online recorder integration."""
    def __init__(self,bundle,*,perception_identity=None):
        self.root=Path(bundle).resolve();self.spec=json.loads((self.root/'bundle_manifest.json').read_text())
        if (self.spec.get('version')!='offline-component-review-bundle-1'or
                self.spec.get('candidate_use')not in ['offline_only','diagnostic_only']):
            raise ValueError('component review requires explicit offline scope')
        self.identity=validate_identity(self.spec['perception_identity'])
        if perception_identity is not None and validate_identity(perception_identity)!=self.identity:
            raise ValueError('component review perception identity differs')
        self.verify_unchanged();self.profile=SpatialProfile.load()
        if self.spec['profile']!=self.profile.version or self.spec['regions_sha256']!=self.profile.regions_sha256:
            raise ValueError('component review geometry differs')
        if (self.spec['review_target_definition']!=definition(16)or
                self.spec['review_target_definition_sha256']!=visibility_definition_sha256(definition(16))):
            raise ValueError('component review target definition differs')
        self.quality_columns=self.spec['quality_columns'];self.fn_columns=self.spec['FN_columns']
        self.columns=list(dict.fromkeys(self.quality_columns+self.fn_columns))
        if self.columns!=self.spec['ordered_features']:raise ValueError('component review feature union differs')
        self.model=SpatialQualityGP.load(self.root/'quality_model.npz')
        self.fn=SpatialQualityGP.load(self.root/'FN_model.npz')
        self.fp=SpatialQualityGP.load(self.root/'component_FP_model.npz')
        for model,columns,names in [
                (self.model,self.quality_columns,['whole_frame_lane_iou']),
                (self.fn,self.fn_columns,['near_coherent_FN','far_coherent_FN','offroad_FP']),
                (self.fp,list(FEATURES),['near_component_unmatched_prediction_fraction_r1'])]:
            validate_model_perception(model,self.spec)
            if (model.feature_names_.tolist()!=columns or model.target_names_.tolist()!=names or
                    str(model.profile_version_)!=self.profile.version or
                    str(model.regions_sha256_)!=self.profile.regions_sha256):
                raise ValueError('component review GP schema differs')
        self.environment=SceneEnvironment(self.root/'environment')
        self.policy=json.loads((self.root/'policy.json').read_text())
        if (self.policy['version']!='offline-component-review-policy-1'or
                self.policy['FN_utility_weights']!=[1.,0.,.5]or
                self.policy['FP_severity_floor']!=.2 or
                self.policy['FP_LCB_beta']not in [0.,1.645]):
            raise ValueError('unknown component review policy')
        for gate in self.policy['gates'].values():
            if gate['near_override']:raise ValueError('component review channels have separate explicit gates')
        fp_gate=self.policy['gates']['FP']
        if min([fp_gate['global_entry_score']]+[v['entry_score']for v in fp_gate['groups'].values()])<.2:
            raise ValueError('component FP gate must preserve the explicit severity floor')
        lookup={n:i for i,n in enumerate(self.columns)}
        self.qt=[lookup[n]for n in self.quality_columns];self.ft=[lookup[n]for n in self.fn_columns]

    def verify_unchanged(self):
        required={'quality_model.npz','FN_model.npz','component_FP_model.npz','policy.json',
            *['environment/'+n for n in ['environment_manifest.json','weather.npz','lighting.npz',
                                        'presence.npz','centers.npz','transforms.npz']]}
        if not required.issubset(self.spec['artifact_sha256']):raise ValueError('incomplete component inventory')
        for name,digest in self.spec['artifact_sha256'].items():
            path=(self.root/name).resolve();path.relative_to(self.root)
            if sha256_file(path)!=digest:raise ValueError('component review artifact changed: '+name)

    def predict(self,vectors,environment_vectors,*,components):
        x=np.asarray(vectors,float);features=np.asarray(components['X']);areas=np.asarray(components['areas'])
        offsets=np.asarray(components['offsets'])
        if (x.ndim!=2 or x.shape[1]!=len(self.columns)or not np.isfinite(x).all()or
                len(environment_vectors)!=len(x)or features.ndim!=2 or features.shape[1]!=len(FEATURES)or
                not np.isfinite(features).all()or areas.shape!=(len(features),)or
                offsets.dtype.kind not in 'iu'or offsets.shape!=(len(x)+1,)or offsets[0]!=0 or
                offsets[-1]!=len(features)or(np.diff(offsets)<0).any()or(np.diff(offsets)>64).any()):
            raise ValueError('aligned bounded component review inputs required')
        env=self.environment.predict(environment_vectors)
        quality=np.clip(self.model.predict_mean(x[:,self.qt])[:,0],0,1)
        mean=self.fn.predict_mean(x[:,self.ft]);fn=mean@np.array([1.,0.,.5]);fp=[];sd=[];support=[]
        for a,b in zip(offsets[:-1],offsets[1:]):
            value=aggregate_component_GP(self.fp,features[a:b],areas[a:b],uncertainty=True)
            fp.append(value['raw_FP_fraction_mean']);sd.append(value['FP_fraction_latent_sd']);support.append(value['supported'])
        fp=np.asarray(fp);sd=np.asarray(sd);support=np.asarray(support)
        conservative=np.where(support,fp-self.policy['FP_LCB_beta']*sd,0)
        f=conditioned_review_score(fn,fn,env,self.policy['gates']['FN'])
        p=conditioned_review_score(conservative,conservative,env,self.policy['gates']['FP'])
        return dict(estimated_iou=quality,review_score=np.maximum(f['normalized_review_score'],p['normalized_review_score']),
            FN_review_ratio=f['normalized_review_score'],FP_review_ratio=p['normalized_review_score'],
            FN_task_means=mean,component_FP_fraction_mean=fp,component_FP_latent_sd=sd,
            component_FP_supported=support,review_score_is_probability=np.zeros(len(x),bool),
            contextual_reference_used=f['used_group_reference']|p['used_group_reference'],**env)


def load_frozen_review(entry,*,scope,perception_identity=None):
    """Component research artifacts can never enter an online-eligible freeze."""
    kind=entry.get('kind','support_aware')
    if kind=='component_offline':
        if scope not in ['offline_only','diagnostic_only']:
            raise ValueError('component review has no online trigger validation')
        return ComponentReview(entry['bundle'],perception_identity=perception_identity)
    if kind!='support_aware':raise ValueError('unknown frozen review kind')
    from .support_aware_review import SupportAwareReview
    return SupportAwareReview(entry['bundle'],perception_identity=perception_identity)
