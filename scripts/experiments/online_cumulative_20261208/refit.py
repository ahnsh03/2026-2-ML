"""Fit one route-free online GP on the final GP-arm perception checkpoint.

Uses the same container mounts as the two corrected studies, plus /out for
staging. Only already admitted GP images are used for fitting and calibration.
"""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from common_run import historical, protected_rows, sha
from extract import (COL, ENV, UNION, PROFILE, deterministic, read_native, stats,
                     reduce_heads, extract_selected_features, load_target_model)
from score import tensors
from select_arms import truth, choose, SpatialQualityGP, CUT, W, percentile
from quality_estimation.compact_environment import descriptors, assignment
from quality_estimation.perception_identity import identity_from_adaptation

OUT = Path('/out')
MODEL = Path('/bank/round3/GP/model')
def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def extract(rows, model):
    outputs = []
    with ThreadPoolExecutor(5) as readers, ThreadPoolExecutor(4) as workers:
        for start in range(0, len(rows), 8):
            items = list(readers.map(read_native, rows[start:start+8]))
            dd, pp, pr = tensors(model, [item[0] for item in items])
            def job(args):
                item, drive, prob, pred = args
                _, geom, rgb, gt, visible = item
                features = extract_selected_features(rgb, reduce_heads(drive, prob, geom),
                                                     PROFILE, UNION, marking_probability=prob)
                return (features, *stats(pred, gt, visible))
            outputs.extend(workers.map(job, zip(items, dd, pp, pr)))
            if start % 512 == 0: print('inferred', start, '/', len(rows), flush=True)
    z, raw, visible, counts = map(np.stack, zip(*outputs))
    y, valid, targets = truth(dict(raw=raw, visible=visible, counts=counts))
    return z[:, [UNION.index(n) for n in COL]], z[:, [UNION.index(n) for n in ENV]], y, valid, targets['critical']

def main():
    deterministic()
    ident = identity_from_adaptation(MODEL)
    assert ident['checkpoint_sha256'] == 'b4257ffacbfbfd9a2018bb82c72f9a97902f388aeab68c45cecb3abf054f2308'
    model = load_target_model(MODEL/'checkpoint.pt', 'cuda', weights='model')
    model.model.eval()
    prior = historical('round4', 'GP')
    assert len(prior) == 12288
    links = np.array([r['site'] for r in prior])
    strata = np.array([r['stratum'] for r in prior])
    fold = np.array([r['fold'] for r in prior])
    train = choose(np.flatnonzero(fold >= 2), links, strata, 3000, 260512)
    cal = choose(np.flatnonzero(fold == 1), links, strata, 1000, 260513)
    assert set(links[train]).isdisjoint(links[cal])
    held = [r for r in protected_rows('general_validation') if r['site'] not in set(links)]
    assert held and set(r['sample_id'] for r in held).isdisjoint(r['sample_id'] for r in prior)
    samples = [prior[i] for i in [*train,*cal]] + held
    x, env, y, valid, critical = extract(samples, model)
    ids = np.array([r['sample_id'] for r in samples])
    idx = choose(np.flatnonzero(valid[:len(train)]), links[train], strata[train], 1400, 260512)
    assert len(idx)==1400
    calibration = np.arange(len(train),len(train)+len(cal)); test = np.arange(len(train)+len(cal),len(samples))
    q = json.loads(Path('/pilot/nonjunction_cycle/gp/metrics.json').read_text())['folds']['joint28'][0]
    gp = SpatialQualityGP(length_multiplier=q['length'], noise_variance=q['noise'], task_correlation=.5).fit(x[idx], y[idx])
    gp.feature_names_=np.array(COL);gp.checkpoint_sha256_=ident['checkpoint_sha256']
    gp.target_names_=np.array(['whole_frame_lane_iou','near_error','far_error','upper_hood_fp'])
    gp.save(OUT/'joint_gp.npz')
    appearance=next(r['fitted'][0] for r in json.loads(Path('/pilot/environment_extended/environment.json').read_text())['rows'] if r['variant']=='refitted_photometric8_k5_s301202')
    save('appearance.json', appearance)
    m, cov=gp.predict(x[calibration], observation=False)
    noise=gp.noise_variance*gp.y_scale_[0]**2
    sigma=np.sqrt(np.maximum(cov[:,0,0]+noise,1e-9))
    normal=np.isfinite(y[calibration,0])
    res=(y[calibration,0][normal]-m[:,0].clip(0,1)[normal])/sigma[normal]
    bounds=np.quantile(res,[.05,.95]).tolist()
    ref=np.sort(m[:,1:]@W)
    def priorities(ii,means):
        group,dist=assignment(descriptors(env[ii],ENV,'photometric8'),appearance['mean'],appearance['scale'],appearance['centers'])
        bands=np.where(dist>np.asarray(appearance['limits'])[group],3,np.array([0,0,1,2,2])[group])
        return np.where(means[:,0].clip(0,1)<CUT[bands],percentile(means[:,1:]@W,ref),0.)
    cal_score=priorities(calibration,m)
    entry=max(.5/len(ref),float(np.quantile(cal_score,.8,method='higher')))
    exit_score=.9*entry
    information=.5*np.log1p(np.maximum(cov[:,0,0],0)/noise)
    save('calibration.json',dict(reference=ref.tolist(),interval=bounds,entry=entry,exit=exit_score,
                                   audit_nats=float(np.quantile(information,.95)),cal_valid_iou=int(normal.sum())))
    pred,tcov=gp.predict(x[test], observation=False)
    real=y[test,0];defined=np.isfinite(real);score=priorities(test,pred);take=score>=entry
    scale=np.sqrt(np.maximum(tcov[:,0,0]+noise,1e-9));mu=pred[:,0].clip(0,1)
    within=(real>=np.clip(mu+bounds[0]*scale,0,1))&(real<=np.clip(mu+bounds[1]*scale,0,1))
    save('validation.json',dict(identity=ident,fit=len(idx),calibration=len(cal),protocol_fold=0,
        held_rows=len(test),held_roads=len(set(r['site'] for r in held)),defined_iou=int(defined.sum()),
        quality_mae=float(np.abs(mu[defined]-real[defined]).mean()),interval_coverage=float(within[defined].mean()),
        pointwise_gated_selected=int(take.sum()),critical_total=int(critical[test].sum()),critical_found=int(critical[test][take].sum()),
        cal_selected=int((cal_score>=entry).sum()),seed=260512,profile=PROFILE.version,regions_sha256=PROFILE.regions_sha256,
        fit_id_sha256=__import__('hashlib').sha256('\n'.join(ids[idx]).encode()).hexdigest(),
        source_checkpoint=sha(MODEL/'checkpoint.pt'),source_admissions=[sha((Path('/storage') if n==1 else Path('/bank'))/f'round{n}/GP/admissions.jsonl') for n in [1,2,3]]))
    np.savez_compressed(OUT/'verification.npz',ids=ids[test],x=x[test],env=env[test],means=pred,review_score=score,sd=np.sqrt(np.maximum(tcov[:,0,0],0)))
    save('members.json',dict(fit=ids[idx].tolist(),calibration=ids[calibration].tolist(),held=ids[test].tolist()))
    print((OUT/'validation.json').read_text())
if __name__=='__main__':main()
