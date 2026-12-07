"""RGB-only display of the frozen Round 1 joint GP, alongside the independent recorder."""
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from common.bridge import load_target_model, sha256_file
from .compact_environment import assignment, descriptors, raw_columns
from .roi10 import reduce_heads
from .selected_region_features import extract_selected_features
from .spatial_features import SpatialProfile
from .spatial_gp import SpatialQualityGP


class JointSceneMonitor:
    def __init__(self, device):
        models = Path(__file__).resolve().parents[2] / 'models'
        root = models / 'review/curve-joint28/primary'
        spec_path = root / 'display.json'
        self.spec = json.loads(spec_path.read_text())
        self.identity = sha256_file(spec_path)
        checkpoint = models / 'perception/m-v6-monitor/checkpoint.pt'
        gp_path = root / 'posterior_mean.npz'
        if (sha256_file(checkpoint) != self.spec['inference_checkpoint_sha256']
                or sha256_file(gp_path) != self.spec['posterior_mean_sha256']):
            raise ValueError('Scene monitor artifacts differ from the frozen model')
        self.model = load_target_model(checkpoint, device, weights='model').model
        self.gp = SpatialQualityGP.load(gp_path)
        self.profile = SpatialProfile.load()
        if (self.profile.regions_sha256 != self.spec['regions_sha256']
                or str(self.gp.checkpoint_sha256_) != self.spec['source_perception_sha256']
                or self.gp.n_features_in_ != 28 or len(self.gp.y_mean_) != 4):
            raise ValueError('Scene monitor GP input, outputs or geometry differ')
        self.features = self.gp.feature_names_.tolist()
        self.environment_columns = raw_columns('photometric8')
        self.columns = list(dict.fromkeys(self.features + self.environment_columns))
        self.environment_indices = [self.columns.index(name) for name in self.environment_columns]

    @torch.inference_mode()
    def score(self, tensor, rgb, geometry):
        drive, mark = self.model(tensor)
        probabilities = mark.float().softmax(1).cpu().numpy()[0]
        heads = reduce_heads(drive.argmax(1).cpu().numpy()[0], probabilities, geometry)
        values = extract_selected_features(rgb, heads, self.profile, self.columns,
                                           marking_probability=probabilities)[None]
        means = self.gp.predict_mean(values[:, :len(self.features)])[0]
        appearance = descriptors(values[:, self.environment_indices], self.environment_columns, 'photometric8')
        env = self.spec['appearance']
        groups, distance = assignment(appearance, env['mean'], env['scale'], env['centers'])
        group = int(groups[0])
        outside = bool(distance[0] > env['limits'][group])
        band = 'OOD' if outside else ('0+1', '0+1', '2', '3+4', '3+4')[group]
        cutoff = self.spec['cutoffs'][band]
        quality = float(np.clip(means[0], 0, 1))
        utility = float(means[1:] @ self.spec['weights'])
        reference = self.gp.calibration_utility
        percentile = (reference.searchsorted(utility, 'left') + reference.searchsorted(utility, 'right')) / (2 * len(reference))
        top = geometry.pad_ltrb[1]
        mask = probabilities.argmax(0)[top:top + geometry.resized_hw[0]].astype(np.uint8)
        ok, png = cv2.imencode('.png', mask)
        if not ok:
            raise RuntimeError('Could not encode scene monitor prediction')
        return dict(estimated_iou=quality, cutoff=cutoff, appearance_group=group, outside_reference=outside,
                    review_candidate=quality < cutoff, priority_percentile=float(percentile),
                    error_means=means[1:].tolist(), weighted_error=utility,
                    marking_class_mask_png=base64.b64encode(png).decode('ascii'))
