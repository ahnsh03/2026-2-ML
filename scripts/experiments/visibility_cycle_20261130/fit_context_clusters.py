"""Fit portable e-means RGB context alternatives using fitting-role images only."""
from pathlib import Path
import argparse
import json
import shutil
import inspect
import sys
import numpy as np
import faiss
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from faiss.contrib.e_means import NumpyEmeans
from common.bridge import sha256_file
from quality_estimation.scene_environment import SceneEnvironment, PHOTO_COLUMNS, photo_summary
from quality_estimation.rgb_context_embedding import rgb_context_embedding
from quality_estimation.fit_population import require_fitting_population


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['reference-environment', 'fit-pack', 'fit-index', 'fit-histograms', 'schema', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--clusters', type=int, nargs='+', default=[8, 16])
    p.add_argument('--seeds', type=int, nargs='+', default=[301130, 301131, 301132])
    p.add_argument('--representations',nargs='+',
        choices=['photometric_pca8','photometric_presence_pca10','rgb_hist_pca16'],
        default=['photometric_pca8','photometric_presence_pca10'])
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve context-cluster fits')
    a.output.mkdir(parents=True)
    reference = SceneEnvironment(a.reference_environment);schema = json.loads(a.schema.read_text())
    with np.load(a.fit_pack) as z:
        data = {k: z[k] for k in z.files}
    with np.load(a.fit_histograms) as z:
        hist = z['X'];ids = z['ids'];columns = z['columns'].tolist();pixels = z['input_pixel_sha256']
    if ids.tolist() != data['ids'].tolist() or not np.array_equal(pixels, data['input_pixel_sha256']):
        raise ValueError('RGB clustering fitting membership or pixels differ')
    receipt = json.loads(a.fit_pack.with_suffix('.json').read_text())
    role_sha = require_fitting_population(ids.tolist(), a.fit_index, receipt)
    if receipt['sha256'] != sha256_file(a.fit_pack):
        raise ValueError('context fitting pack changed')
    if columns != reference.hist_columns:
        raise ValueError('reference classifier RGB order differs')
    raw = data['rgb'][:, [schema['rgb'].index(n) for n in PHOTO_COLUMNS]]
    photo = photo_summary(raw);hs = StandardScaler().fit(hist);scaled = hs.transform(hist)
    pca = PCA(16, whiten=True, svd_solver='full').fit(scaled);ps = StandardScaler().fit(photo)
    t = dict(hist_mean=hs.mean_, hist_scale=hs.scale_, pca_mean=pca.mean_,
             pca_components=pca.components_, pca_variance=pca.explained_variance_,
             photo_mean=ps.mean_, photo_scale=ps.scale_, illumination_edges=np.quantile(photo[:, 0], [.33, .67]))
    presence = reference.models['presence'].predict_proba(hist)
    records = [];labels = {}
    for representation in a.representations:
        embedding = (pca.transform(scaled)if representation=='rgb_hist_pca16'else
                     rgb_context_embedding(hist, photo, presence, t, representation))
        active = np.flatnonzero(embedding.var(0) > 1e-12);xx = np.ascontiguousarray(embedding[:, active], np.float32)
        for k in a.clusters:
            for seed in a.seeds:
                name = representation + '_k' + str(k) + '_s' + str(seed);root = a.output / name;root.mkdir()
                centers = NumpyEmeans(xx.shape[1], k, seed=seed, nepochs=20).train(xx)[0]
                distances = cdist(xx.astype(float), centers, 'sqeuclidean')
                assigned = distances.argmin(1);labels[name] = assigned
                limits = {str(g): float(np.quantile(np.sqrt(distances[assigned == g, g]), .99, method='higher'))
                          if (assigned == g).any() else 0. for g in range(k)}
                for file in ['weather.npz', 'lighting.npz', 'presence.npz']:
                    shutil.copyfile(a.reference_environment / file, root / file)
                np.savez_compressed(root / 'transforms.npz', **t)
                np.savez_compressed(root / 'centers.npz', centers=centers, active=active)
                manifest = dict(version='rgb-scene-environment-1',
                    profile=schema['profile'], regions_sha256=schema['regions_sha256'],
                    ordered_features=reference.columns, classifier_ordered_features=reference.hist_columns,
                    minimum_weather_confidence=reference.spec.get('minimum_weather_confidence',.5),
                    minimum_presence_confidence=reference.spec.get('minimum_presence_confidence',.6),
                    representation=representation, method='official_e_means_ep20',
                    seed=seed, k=k, cluster_distance_limits=limits, ood_classifier_checks=False,
                    training_source_sha256=sha256_file(Path(__file__)),
                    fit_pack_sha256=sha256_file(a.fit_pack), fit_histogram_sha256=sha256_file(a.fit_histograms),
                    fitting_role_index_sha256=role_sha,
                    representation_scope='Unsupervised spatial RGB histogram PCA; all16 fitted coordinates'if representation=='rgb_hist_pca16'else
                    'Unsupervised RGB PCA and photometric context' if representation=='photometric_pca8'
                    else 'RGB PCA/photo context plus a frozen supervised RGB marking-presence classifier',
                    semantic_mapping_scope='No old cluster semantic labels transferred; frozen RGB classifiers are separate diagnostic outputs',
                    offline_fit_execution=dict(python=sys.version.split()[0],numpy=np.__version__,faiss=faiss.__version__,
                        official_e_means_source_sha256=sha256_file(Path(inspect.getfile(NumpyEmeans)))),
                    assignment='Nearest final center, shared offline/online implementation')
                manifest['artifact_sha256'] = {f.name: sha256_file(f) for f in root.iterdir()}
                (root / 'environment_manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
                online = SceneEnvironment(root).predict(np.c_[hist, raw])
                if not np.array_equal(online['environment_cluster'], assigned):
                    raise ValueError('portable RGB cluster assignment differs')
                light = np.where(np.isin(data['hour'], [5, 21, 0, 1, 2, 3, 4, 22, 23]), 2,
                                 np.where(np.isin(data['hour'], [6, 7, 8, 18, 19, 20]), 1, 0))
                rec = dict(name=name, representation=representation, k=k, seed=seed,
                    environment_manifest_sha256=sha256_file(root / 'environment_manifest.json'),
                    rows=len(hist), sizes=np.bincount(assigned, minlength=k).tolist(),
                    fit_weather_AMI=float(adjusted_mutual_info_score(data['weather'], assigned)),
                    fit_lighting_AMI=float(adjusted_mutual_info_score(light, assigned)),
                    fit_ood_rate=float(online['environment_ood'].mean()))
                records.append(rec);print('CONTEXT COMPLETE', name, flush=True)
    stability = {}
    for rep in a.representations:
        for k in a.clusters:
            names = [r['name'] for r in records if r['representation']==rep and r['k']==k]
            stability[rep + '_k' + str(k)] = [float(adjusted_rand_score(labels[l], labels[r]))
                for i,l in enumerate(names) for r in names[i+1:]]
    (a.output / 'complete.json').write_text(json.dumps(dict(records=records, seed_stability_ARI=stability,
        source_sha256=sha256_file(Path(__file__)), role='fit only; no confirmed weather/time discovery or policy gain from fit statistics'), indent=2) + '\n')


if __name__ == '__main__':
    main()
