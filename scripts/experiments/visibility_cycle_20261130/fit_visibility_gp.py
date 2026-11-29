"""Fit visibility-proxy error GPs with a fixed existing recipe and fixed X."""
from pathlib import Path
import argparse
import json
import time
import numpy as np
from common.bridge import sha256_file
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.spatial_identity import bind_model_perception, validate_pack_perception
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_targets import support_aware_targets
from quality_estimation.visibility_targets import visible_error_severity
from quality_estimation.fit_population import require_fitting_population


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['bundle', 'fit-pack', 'fit-index', 'dense-pack', 'schema', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--targets', nargs='+', default=['counts_contrast02', 'counts_contrast04', 'counts_contrast02_cnr1'])
    p.add_argument('--severity', action='store_true', help='Regress continuous valid-region deficits instead of binary events')
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve GP fit')
    a.output.mkdir(parents=True)
    bundle = SupportAwareReview(a.bundle);schema = json.loads(a.schema.read_text())
    receipt = json.loads(a.fit_pack.with_suffix('.json').read_text())
    validate_pack_perception(receipt, bundle.identity, 'model_state_dict')
    if receipt['sha256'] != sha256_file(a.fit_pack):
        raise ValueError('fit pack bytes changed')
    dense_receipt = json.loads(a.dense_pack.with_suffix('.json').read_text())
    if dense_receipt['perception_identity'] != bundle.identity or dense_receipt['sha256'] != sha256_file(a.dense_pack):
        raise ValueError('dense targets belong to different perception or bytes')
    with np.load(a.fit_pack) as z:
        data = {k: z[k] for k in z.files}
    with np.load(a.dense_pack) as z:
        dense = {k: z[k] for k in z.files if k.startswith('counts') or k in ['ids', 'input_pixel_sha256']}
    if data['ids'].tolist() != dense['ids'].tolist():
        raise ValueError('fixed-X and visibility targets differ in membership')
    if not np.array_equal(data['input_pixel_sha256'], dense['input_pixel_sha256']):
        raise ValueError('fixed-X and visibility targets use different RGB pixels')
    role_sha = require_fitting_population(data['ids'].tolist(), a.fit_index, receipt)
    x = feature_matrix(data, schema, bundle.error_columns)
    if not np.array_equal(data['counts'], dense['counts']):
        raise ValueError('original dense count parity failed')
    recipe = {name: getattr(bundle.errors, name) for name in [
        'length_multiplier', 'noise_variance', 'task_correlation', 'feature_groups',
        'kernel_mode', 'kernel_group_weights']}
    records = {}
    for name in a.targets:
        began = time.monotonic()
        y = visible_error_severity(dense[name]) if a.severity else support_aware_targets(dense[name])['error_targets']
        model = SpatialQualityGP(**recipe).fit(x, y)
        model.feature_names_ = np.asarray(bundle.error_columns)
        model.target_names_ = np.array(['near_visible_deficit', 'far_visible_deficit', 'offroad_fp_deficit'] if a.severity else
                                     ['near_visible_supported_error', 'far_visible_supported_error', 'offroad_supported_fp'])
        model.profile_version_ = np.array(schema['profile'])
        model.regions_sha256_ = np.array(schema['regions_sha256'])
        bind_model_perception(model, bundle.identity, 'model_state_dict')
        dest = a.output / (name + '.npz');model.save(dest)
        predictions = model.predict(x[:32])[0];reloaded = SpatialQualityGP.load(dest).predict(x[:32])[0]
        if not np.array_equal(predictions, reloaded):
            raise ValueError('saved GP does not reproduce fit predictions')
        record = dict(target=name, target_mode='continuous_severity' if a.severity else 'binary_events',
                      rows=len(y), positive_counts=(y > 0).sum(0).astype(int).tolist(), target_means=y.mean(0).tolist(),
                      columns=bundle.error_columns, recipe=recipe, perception_identity=bundle.identity,
                      fit_pack_sha256=sha256_file(a.fit_pack), dense_pack_sha256=sha256_file(a.dense_pack),
                      fitting_role_index_sha256=role_sha,
                      model_sha256=sha256_file(dest), target_proxy_receipt_sha256=sha256_file(a.dense_pack.with_suffix('.json')),
                      source_sha256=sha256_file(Path(__file__)), elapsed_seconds=time.monotonic() - began,
                      model_target_semantics='RGB-GT photometric visibility-proxy labels, not original raw-GT events or human-validated visibility',
                      no_new_perception_training=True)
        dest.with_suffix('.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
        records[name] = record
        print('GP COMPLETE', name, record['elapsed_seconds'], flush=True)
    (a.output / 'complete.json').write_text(json.dumps(records, indent=2) + '\n')


if __name__ == '__main__':
    main()
