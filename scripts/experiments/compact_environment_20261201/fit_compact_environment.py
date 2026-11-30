"""Fit small e-means appearance models on declared fitting-role RGB only."""
from pathlib import Path
import argparse
import inspect
import json
import sys
import numpy as np
import faiss
from faiss.contrib.e_means import NumpyEmeans
from sklearn.metrics import adjusted_rand_score

from common.bridge import sha256_file
from quality_estimation.compact_environment import (
    VERSION, VIEWS, descriptor_names, raw_columns, descriptors, assignment, CompactSceneEnvironment)
from quality_estimation.fit_population import require_fitting_population
from quality_estimation.region_feature_views import feature_matrix


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['fit-pack', 'fit-index', 'schema', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--views', nargs='+', choices=list(VIEWS),
                   default=['illumination4', 'photometric6', 'photometric8'])
    p.add_argument('--clusters', type=int, nargs='+', default=[3, 4, 5])
    p.add_argument('--seeds', type=int, nargs='+', default=[301201, 301202, 301203])
    a = p.parse_args()
    if a.output.exists() or any(k not in [3, 4, 5] for k in a.clusters):
        raise ValueError('new output and3..5 frozen groups required')
    receipt = json.loads(a.fit_pack.with_suffix('.json').read_text())
    if receipt['sha256'] != sha256_file(a.fit_pack):
        raise ValueError('fitting pack bytes differ')
    with np.load(a.fit_pack, allow_pickle=False) as z:
        data = {key: z[key] for key in ['ids', 'rgb']}
    role_sha = require_fitting_population(data['ids'].tolist(), a.fit_index, receipt)
    schema = json.loads(a.schema.read_text())
    a.output.mkdir(parents=True)
    faiss.omp_set_num_threads(2)
    records = []; labels = {}
    for view in a.views:
        columns = raw_columns(view)
        raw = feature_matrix(data, schema, columns)
        x = descriptors(raw, columns, view)
        mean = x.mean(0); scale = np.maximum(x.std(0), .03)
        xx = np.ascontiguousarray(np.clip((x-mean)/scale, -4., 4.), dtype=np.float32)
        brightness = .5*x[:, 0]+.5*x[:, 1]
        edges = np.quantile(brightness, [1/3, 2/3])
        if edges[0] >= edges[1]:
            raise ValueError('fitting RGB lacks three brightness ranges')
        for k in a.clusters:
            for seed in a.seeds:
                name = view+'_k'+str(k)+'_s'+str(seed)
                root = a.output/name; root.mkdir()
                centers = NumpyEmeans(xx.shape[1], k, seed=seed, nepochs=20).train(xx)[0]
                fitted_group,_ = assignment(x,mean,scale,centers)
                fitted_brightness = [brightness[fitted_group==g].mean() for g in range(k)]
                order = np.argsort(fitted_brightness, kind='stable')
                centers = centers[order].astype(np.float64)
                group, distance = assignment(x, mean, scale, centers)
                counts = np.bincount(group, minlength=k)
                if (counts < 20).any():
                    raise ValueError('compact group has insufficient fitting support')
                limits = np.asarray([np.quantile(distance[group == g], .99, method='higher') for g in range(k)])
                np.savez_compressed(root/'compact_state.npz', mean=mean, scale=scale,
                                    centers=centers, distance_limits=limits)
                spec = dict(version=VERSION, representation=view, method='official_e_means_ep20',
                    seed=seed, k=k, profile=schema['profile'], regions_sha256=schema['regions_sha256'],
                    ordered_features=columns, descriptor_names=descriptor_names(view),
                    scale_floor=.03, standardized_clip=[-4., 4.],
                    coarse_brightness_edges=edges.tolist(),
                    appearance_labels=['appearance_'+str(g)+'_of_'+str(k) for g in range(k)],
                    center_order='Ascending fitted hood/upper brightness; group IDs are frozen model identities',
                    assignment='Float64 nearest final center, exact shared implementation',
                    clock_weather_or_NN_prediction_inputs=False,
                    fitting_role_index_sha256=role_sha, fit_pack_sha256=sha256_file(a.fit_pack),
                    source_sha256=sha256_file(Path(__file__)),
                    implementation_sha256=sha256_file(Path(inspect.getfile(CompactSceneEnvironment))),
                    execution=dict(python=sys.version.split()[0], numpy=np.__version__, faiss=faiss.__version__,
                                   e_means_sha256=sha256_file(Path(inspect.getfile(NumpyEmeans)))),
                    artifact_sha256={'compact_state.npz': sha256_file(root/'compact_state.npz')},
                    scope='RGB appearance groups ordered by fitting-only observed brightness; no inferred clock hour or certified visibility')
                spec['appearance_labels']={3:['RGB-low','RGB-mid','RGB-high'],
                    4:['RGB-low','RGB-dim','RGB-mid','RGB-high'],
                    5:['RGB-low','RGB-dim','RGB-mid','RGB-light','RGB-high']}[k]
                (root/'environment_manifest.json').write_text(json.dumps(spec, indent=2, allow_nan=False)+'\n')
                online = CompactSceneEnvironment(root).predict(raw)
                if not np.array_equal(online['environment_cluster'], group):
                    raise ValueError('fit/runtime appearance assignment differs')
                labels[name] = group
                records.append(dict(name=name, view=view, k=k, seed=seed, rows=len(x),
                    manifest_sha256=sha256_file(root/'environment_manifest.json'),
                    group_rows=counts.tolist(), fitting_OOD_rate=float(online['environment_ood'].mean()),
                    group_RGB_brightness=[float(brightness[group == g].mean()) for g in range(k)]))
                print('FITTED', name, counts.tolist(), flush=True)
    stability = {}
    for view in a.views:
        for k in a.clusters:
            names = [r['name'] for r in records if r['view'] == view and r['k'] == k]
            stability[view+'_k'+str(k)] = [float(adjusted_rand_score(labels[l], labels[r]))
                for i, l in enumerate(names) for r in names[i+1:]]
    (a.output/'complete.json').write_text(json.dumps(dict(records=records,
        fitting_seed_stability_ARI=stability, source_sha256=sha256_file(Path(__file__)),
        GT_used=False, simulator_tags_used_for_assignment=False,
        scope='Fitting-role geometry and RGB only. Development policy effects evaluated separately.'), indent=2)+'\n')


if __name__ == '__main__':
    main()
