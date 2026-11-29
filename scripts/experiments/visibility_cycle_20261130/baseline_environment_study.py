"""Opened-Dev comparison of context gates; never a confirmation or publisher."""
from pathlib import Path
import argparse
import json
import math
import numpy as np
from common.bridge import sha256_file
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.scene_environment import PHOTO_COLUMNS
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.conditioned_review import fit_conditioned_gate, conditioned_review_score
from quality_estimation.support_review_selection import select_supported_review
from quality_estimation.spatial_gp import SpatialQualityGP


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def environment_vectors(data, histogram, schema, model):
    h = load(histogram)
    if h['ids'].tolist() != data['ids'].tolist() or h['columns'].tolist() != model.hist_columns:
        raise ValueError('environment membership or histogram order differs')
    if not np.array_equal(h['input_pixel_sha256'], data['input_pixel_sha256']):
        raise ValueError('environment and review RGB inputs differ')
    return np.c_[h['X'], data['rgb'][:, [schema['rgb'].index(n) for n in PHOTO_COLUMNS]]]


def window_selection(ids, score):
    selected = []
    for start in range(0, len(ids), 100):
        w = np.arange(start, min(start + 100, len(ids)))
        take, _, _ = select_supported_review(ids[w], score[w], np.zeros(len(w)),
            np.zeros(len(w), int), math.ceil(len(w) * .1), beta=0, balanced_floor=0,
            audit_fraction=.1, information_fraction=0, information_mode='pointwise', seed=301130)
        selected.extend(w[take])
    return np.asarray(selected, int)


def metrics(mask, data, target):
    normal = ~target['error_targets'][:, [0, 2]].astype(bool).any(1)
    critical = ~normal
    fn, fp = target['near']['false_negative'], target['near']['false_positive']
    def fraction(num, den):
        return float(np.sum(num) / np.sum(den)) if np.sum(den) else None
    def subset(where):
        n = normal & where;e = critical & where;s = mask & where
        return dict(rows=int(where.sum()), selected=int(s.sum()), critical_errors=int(e.sum()),
                    critical_recall=fraction(mask & e, e), critical_precision=fraction(s & critical, s),
                    normal_false_request_rate=fraction(mask & n, n),
                    near_fn_recall=fraction(mask & fn & where, fn & where),
                    near_fp_recall=fraction(mask & fp & where, fp & where))
    return dict(overall=subset(np.ones(len(mask), bool)),
                by_hour={str(h): subset(data['hour'] == h) for h in np.unique(data['hour'])},
                absent_GT=subset(target['whole_gt_pixels'] < 50),
                by_road={str(r): subset(data['site'] == r) for r in np.unique(data['site'])})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True);p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve opened-Dev context analysis')
    a.output.mkdir(parents=True)
    spec = json.loads(a.inputs.read_text());model = SupportAwareReview(Path(spec['bundle']))
    error_model = SpatialQualityGP.load(spec['error_model']) if spec.get('error_model') else model.errors
    if error_model.feature_names_.tolist() != model.error_columns:
        raise ValueError('experimental error-model feature order differs')
    schema = json.loads(Path(spec['schema']).read_text());data = {};predictions = {};dense = {}
    for key, entry in spec['datasets'].items():
        data[key] = load(entry['pack'])
        dense[key] = load(entry['dense'])
        if dense[key]['ids'].tolist() != data[key]['ids'].tolist():
            raise ValueError('dense/review IDs differ')
        x = feature_matrix(data[key], schema, model.error_columns)
        error, _ = error_model.predict(x, observation=False)
        env = model.environment.predict(environment_vectors(
            data[key], Path(entry['environment']), schema, model.environment))
        predictions[key] = dict(error=error, score=error @ model.weights, environment=env)
        np.savez_compressed(a.output / (key + '_predictions.npz'), ids=data[key]['ids'],
                            error=error, score=error @ model.weights, **env)
    cal = predictions['calibration'];policies = {};results = {}
    for target_name in ['counts', 'counts_contrast02', 'counts_contrast04', 'counts_contrast02_cnr1']:
        ct = support_aware_targets(dense['calibration'][target_name])
        normal = ~ct['error_targets'][:, [0, 2]].astype(bool).any(1)
        for grouping in ['global', 'cluster', 'appearance', 'cluster_appearance']:
            for override in [False, True]:
                name = target_name + '_' + grouping + ('_near_guard' if override else '')
                policies[name] = fit_conditioned_gate(cal['score'], cal['error'][:, 0], normal,
                    cal['environment'], data['calibration']['site'], grouping=grouping,
                    maximum_normal_rate=.05, near_override=override)
    for key, source in data.items():
        if key == 'calibration':
            continue
        reference = 'new_GP_original_cutoff_diagnostic' if spec.get('error_model') else 'legacy_op2'
        pp = predictions[key];entries = {reference: pp['score'] / .6119999794683029}
        entries.update({n: conditioned_review_score(pp['score'], pp['error'][:, 0], pp['environment'], policy)[
            'normalized_review_score'] for n, policy in policies.items()})
        results[key] = {}
        for name, score in entries.items():
            take = window_selection(source['ids'], score);fixed = np.zeros(len(score), bool);fixed[take] = True
            point = score >= 1.
            results[key][name] = {target_name: dict(fixed_budget=metrics(fixed, source, support_aware_targets(
                dense[key][target_name])), pointwise_gate=metrics(point, source, support_aware_targets(
                dense[key][target_name]))) for target_name in ['counts', 'counts_contrast02', 'counts_contrast04', 'counts_contrast02_cnr1']}
    (a.output / 'policies.json').write_text(json.dumps(policies, indent=2, allow_nan=False) + '\n')
    report = dict(version='opened-Dev-conditional-gates-1', results=results,
                  experimental_error_model_sha256=sha256_file(spec['error_model']) if spec.get('error_model') else None,
                  inputs_sha256=sha256_file(a.inputs), source_sha256=sha256_file(Path(__file__)),
                  role='opened development, no independent confirmation', changes_to_runtime=False,
                  normal_definition='No near supported FN/FP and no offroad FP under the named target; far-only weakness is separately reported, not safety normality.')
    (a.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('COMPLETE opened-Dev context gates', flush=True)


if __name__ == '__main__':
    main()
