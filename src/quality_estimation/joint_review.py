"""Checkpoint-bound joint28 GP for RGB-only scene scoring and clip acquisition."""
import json
from pathlib import Path
import numpy as np
from common.bridge import sha256_file
from .compact_environment import CompactSceneEnvironment
from .spatial_features import SpatialProfile
from .spatial_gp import SpatialQualityGP, low_quality_probability
from .perception_identity import validate_identity

VERSION = 'joint28-stream-review-1'
TARGETS = ['whole_frame_lane_iou', 'near_error', 'far_error', 'upper_hood_fp']

def load_review(bundle, *, perception_identity=None):
    spec = json.loads((Path(bundle) / 'bundle_manifest.json').read_text())
    if spec['version'] == VERSION:
        return JointReview(bundle, perception_identity)
    from .support_aware_review import SupportAwareReview
    return SupportAwareReview(bundle, perception_identity=perception_identity)

class JointReview:
    kind = error_kind = 'GP'
    conditioning = None

    def __init__(self, bundle, perception_identity):
        self.root = Path(bundle)
        self.spec = json.loads((self.root/'bundle_manifest.json').read_text())
        self.identity = validate_identity(self.spec['perception_identity'])
        if perception_identity is not None and self.identity != perception_identity:
            raise ValueError('joint review does not match perception')
        self.verify_unchanged()
        self.profile = SpatialProfile.load()
        self.environment = CompactSceneEnvironment(self.root/'environment')
        self.model = SpatialQualityGP.load(self.root/'joint_gp.npz')
        self.columns = self.quality_columns = self.error_columns = self.model.feature_names_.tolist()
        self.error_names = TARGETS[1:]
        self.quality_take = list(range(len(self.columns)))
        self.policy = json.loads((self.root/'policy.json').read_text())
        self.iou_conditioning = self.policy
        self.weights = np.asarray(self.policy['utility_weights'])
        self.cutoffs = np.asarray(self.policy['cutoffs'])
        cal = json.loads((self.root/'calibration.json').read_text())
        self.reference = np.asarray(cal['reference'])
        self.interval = np.asarray(cal['interval'])
        self.entry = float(cal['entry'])
        if (self.model.target_names_.tolist() != TARGETS or self.model.n_features_in_ != 28
                or self.columns != self.spec['ordered_features'] or len(set(self.columns)) != 28
                or self.identity['checkpoint_sha256'] != str(self.model.checkpoint_sha256_)
                or self.profile.regions_sha256 != self.spec['regions_sha256']
                or self.profile.version != self.spec['profile']
                or self.weights.tolist() != [1,.25,.5] or self.cutoffs.tolist() != [.5,.7,.7,.6]
                or self.reference.ndim != 1 or not len(self.reference)
                or not np.isfinite(self.reference).all() or (np.diff(self.reference)<0).any()
                or self.interval.shape!=(2,) or not np.isfinite(self.interval).all() or self.interval[0]>self.interval[1]):
            raise ValueError('invalid joint GP calibration, features, targets or identity')

    def verify_unchanged(self):
        expected = {'joint_gp.npz','calibration.json','policy.json','environment/environment_manifest.json','environment/compact_state.npz'}
        hashes = self.spec['artifact_sha256']
        if set(hashes) != expected or any(sha256_file(self.root/name)!=h for name,h in hashes.items()):
            raise ValueError('joint review artifact changed')

    def predict(self, vectors, environment_vectors):
        raw, cov = self.model.predict(vectors, observation=False)
        mean = raw[:,0].clip(0,1)
        errors = raw[:,1:]
        sd = np.sqrt(np.maximum(cov[:,0,0],0))
        scale = np.sqrt(sd**2 + self.model.noise_variance*self.model.y_scale_[0]**2)
        utility = errors @ self.weights
        ref = self.reference
        rank = (np.searchsorted(ref,utility,'left') + np.searchsorted(ref,utility,'right'))/(2*len(ref))
        env = self.environment.predict(environment_vectors)
        bands = np.where(env['environment_ood'],3,np.array([0,0,1,2,2])[env['environment_cluster']])
        cutoff = self.cutoffs[bands]
        below = mean < cutoff
        return dict(IoU_reference_used=np.ones(len(raw),bool),IoU_reference_kind=np.full(len(raw),'appearance_cutoff'),
                    IoU_reference_grouping=np.full(len(raw),'RGB-appearance'),GP_guard_request=rank>=self.entry,
                    GP_guard_kind=np.full(len(raw),'utility_percentile'),estimated_iou=mean,quality_predictive_scale=scale,quality_latent_sd=sd,
                    interval90_lower=(mean+scale*self.interval[0]).clip(0,1),interval90_upper=(mean+scale*self.interval[1]).clip(0,1),
                    review_score=np.where(below,rank,0.),priority_percentile=rank,raw_error_task_mean=errors,
                    error_task_scores=errors.clip(0,1),utility_raw_mean=utility,
                    utility_latent_sd=np.sqrt(np.maximum(np.einsum('i,nij,j->n',self.weights,cov[:,1:,1:],self.weights),0)),
                    low_quality_probability=low_quality_probability(mean,scale,cutoff),review_group=bands,review_threshold=cutoff,
                    quality_below_cutoff=below,quality_gate_request=below,conditional_iou_enabled=np.ones(len(raw),bool),
                    effective_predicted_IoU_cutoff=cutoff,IoU_reference_group=bands,**env)

    def select_with_features(self, ids, predictions, budget, vectors, *, seed=None):
        ids = np.asarray(ids)
        rank = predictions['priority_percentile']
        below = predictions['quality_below_cutoff']
        margin = predictions['estimated_iou'] - predictions['effective_predicted_IoU_cutoff']
        gate = np.flatnonzero(below)
        rest = np.flatnonzero(~below)
        selected = np.r_[gate[np.lexsort((ids[gate],-rank[gate]))],rest[np.lexsort((ids[rest],margin[rest]))]][:budget]
        return selected, predictions['review_score'], dict(reasons=['gated_utility' if below[i] else 'budget_backfill' for i in selected],
                                                          conditional_inclusion_probability=[1.]*len(selected))
