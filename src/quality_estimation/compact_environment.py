"""Small, RGB-only appearance groups shared by research and online inference.

Groups describe observed brightness/contrast, not simulator clock or weather.
FAISS is required only by the offline fitting tool; inference loads frozen
affine descriptors, normalization and centers without a clustering dependency.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

from .spatial_features import SpatialProfile


VERSION = 'compact-RGB-appearance-1'
RAW_COLUMNS = (
    'hood.intensity', 'upper_top_left.intensity', 'upper_top_right.intensity',
    'hood.dark_fraction', 'upper_top_left.dark_fraction', 'upper_top_right.dark_fraction',
    'hood.intensity_p90_minus_p10', 'upper_top_left.intensity_p90_minus_p10',
    'upper_top_right.intensity_p90_minus_p10', 'hood.blue_minus_red',
    'upper_top_left.saturation_median', 'upper_top_right.saturation_median',
)
DESCRIPTOR_NAMES = (
    'hood_brightness', 'upper_brightness', 'hood_dark_fraction', 'upper_dark_fraction',
    'hood_contrast', 'upper_contrast', 'hood_blue_red', 'upper_saturation',
)
VIEWS = {'illumination4': 4, 'photometric6': 6, 'photometric8': 8,
         'road_illumination6': 6}
ROAD_COLUMNS = RAW_COLUMNS[:6] + (
    'far_left.intensity', 'far_right.intensity',
    'near_left.intensity', 'near_right.intensity',
)


def descriptor_names(view):
    if view == 'road_illumination6':
        return list(DESCRIPTOR_NAMES[:4]) + ['far_road_brightness',
                                           'near_minus_far_road_brightness']
    if view not in VIEWS:
        raise ValueError('unknown compact RGB descriptor view')
    return list(DESCRIPTOR_NAMES[:VIEWS[view]])


def raw_columns(view):
    if view not in VIEWS:
        raise ValueError('unknown compact RGB descriptor view')
    if view == 'road_illumination6':
        return list(ROAD_COLUMNS)
    return list(RAW_COLUMNS[:{'illumination4': 6, 'photometric6': 9, 'photometric8': 12}[view]])


def descriptors(raw, columns, view='illumination4'):
    """Intention-based affine RGB summaries; no prediction, tags or GT input."""
    if view not in VIEWS:
        raise ValueError('unknown compact RGB descriptor view')
    x = np.asarray(raw, np.float64)
    columns = list(columns)
    needed = raw_columns(view)
    if (x.ndim != 2 or x.shape[1] != len(columns) or len(set(columns)) != len(columns)
            or not set(needed).issubset(columns) or not np.isfinite(x).all()):
        raise ValueError('finite named RGB columns required for compact appearance')
    x = x[:, [columns.index(n) for n in needed]]
    values = [x[:, 0], .5*(x[:, 1]+x[:, 2]), x[:, 3], .5*(x[:, 4]+x[:, 5])]
    if view == 'road_illumination6':
        far = .5*(x[:, 6]+x[:, 7])
        near = .5*(x[:, 8]+x[:, 9])
        return np.column_stack(values + [far, near-far])
    if VIEWS[view] >= 6:
        values += [x[:, 6], .5*(x[:, 7]+x[:, 8])]
    if VIEWS[view] >= 8:
        values += [x[:, 9], .5*(x[:, 10]+x[:, 11])]
    return np.column_stack(values)


def assignment(raw, mean, scale, centers):
    """Deterministic nearest-center rule also used to audit the fitting output."""
    raw, mean, scale, centers = [np.asarray(v, np.float64) for v in (raw, mean, scale, centers)]
    if (raw.ndim != 2 or mean.shape != (raw.shape[1],) or scale.shape != mean.shape
            or centers.ndim != 2 or centers.shape[1] != raw.shape[1]
            or not 3 <= len(centers) <= 5 or (scale <= 0).any()
            or not all(np.isfinite(v).all() for v in (raw, mean, scale, centers))):
        raise ValueError('bounded compact appearance model dimensions differ')
    z = np.clip((raw-mean)/scale, -4., 4.)
    distances = ((z[:, None, :]-centers[None, :, :])**2).sum(2)
    group = distances.argmin(1)
    nearest = np.sqrt(distances[np.arange(len(z)), group])
    return group, nearest


class CompactSceneEnvironment:
    def __init__(self, directory):
        self.root = Path(directory).resolve()
        manifest=(self.root/'environment_manifest.json').read_bytes()
        self.spec = json.loads(manifest)
        self._manifest_sha256=hashlib.sha256(manifest).hexdigest()
        self.representation = self.spec['representation']
        self.columns = raw_columns(self.representation)
        self.hist_columns = []
        if self.spec.get('version') != VERSION or self.spec.get('ordered_features') != self.columns:
            raise ValueError('unknown compact RGB environment or input order')
        self.verify_unchanged()
        profile = SpatialProfile.load()
        if (self.spec['profile'] != profile.version
                or self.spec['regions_sha256'] != profile.regions_sha256):
            raise ValueError('compact appearance camera geometry differs')
        with np.load(self.root/'compact_state.npz', allow_pickle=False) as z:
            self.mean, self.scale, self.centers, self.limits = [
                z[key] for key in ['mean', 'scale', 'centers', 'distance_limits']]
        d = VIEWS[self.representation]
        if self.spec['descriptor_names'] != descriptor_names(self.representation):
            raise ValueError('compact descriptor meaning/order differs')
        assignment(np.zeros((1, d)), self.mean, self.scale, self.centers)
        if (self.limits.shape != (len(self.centers),) or not np.isfinite(self.limits).all()
                or (self.limits < 0).any() or len(self.centers) != self.spec['k']):
            raise ValueError('invalid compact OOD limits')
        labels = self.spec.get('appearance_labels')
        if not isinstance(labels, list) or len(labels) != self.spec['k'] or len(set(labels)) != len(labels):
            raise ValueError('compact appearance labels must match the frozen centers')

    def verify_unchanged(self):
        if hashlib.sha256((self.root/'environment_manifest.json').read_bytes()).hexdigest()!=self._manifest_sha256:
            raise ValueError('compact appearance manifest changed after loading')
        artifacts = self.spec.get('artifact_sha256', {})
        if 'compact_state.npz' not in artifacts:
            raise ValueError('compact environment has no bound state')
        for relative, expected in artifacts.items():
            path = (self.root/relative).resolve()
            path.relative_to(self.root)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError('compact appearance artifact changed: '+relative)

    def predict(self, vectors):
        values = descriptors(vectors, self.columns, self.representation)
        group, distance = assignment(values, self.mean, self.scale, self.centers)
        ood = distance > self.limits[group]
        brightness = .5*values[:, 0]+.5*values[:, 1]
        # These are appearance labels, never an observed or inferred clock hour.
        boundaries = np.asarray(self.spec['coarse_brightness_edges'], float)
        if boundaries.shape != (2,) or not np.isfinite(boundaries).all() or boundaries[0] >= boundaries[1]:
            raise ValueError('three ordered appearance bands required')
        appearance = np.digitize(brightness, boundaries)
        n = len(values)
        return dict(
            environment_cluster=group, environment_distance=distance, environment_ood=ood,
            environment_kind=np.full(n, VERSION),
            environment_appearance=np.asarray(self.spec['appearance_labels'])[group],
            compact_descriptors=values,
            observed_illumination=brightness, appearance_bin=appearance,
            predicted_weather=np.full(n, -1, int), weather_confidence=np.zeros(n),
            weather_tag_available=np.zeros(n, bool),
            predicted_lighting=np.full(n,-1,int), lighting_confidence=np.zeros(n),
            lighting_tag_available=np.zeros(n,bool),
            lighting_tag_basis=np.full(n, 'RGB appearance only; not clock classification'),
            expected_near_marking_score=np.full(n, -1.),
            expected_near_marking_available=np.zeros(n, bool))
