"""Cal-fit compact RGB references and compare on explicitly opened Dev roads.

Never opens a prospective final population. Raw IoU stays unchanged; the online
policy never reads the GT/clock/weather used to evaluate it here.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,csv,io,json,math,subprocess
import numpy as np
from sklearn.linear_model import QuantileRegressor
from sklearn.metrics import adjusted_mutual_info_score

from common.bridge import sha256_file,git_head
from quality_estimation.compact_environment import CompactSceneEnvironment
from quality_estimation.compact_iou_policy import fit_iou_reference,apply_iou_policy
from quality_estimation.region_feature_views import feature_matrix
from quality_estimation.review_target_registry import targets_for_pack,normal_mask,target_definition
from quality_estimation.spatial_identity import validate_pack_perception,validate_model_perception
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.calibrate_recording import conservative_upper_cutoff
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.support_review_selection import select_supported_review
from quality_estimation.tolerant_review import tolerant_targets


def load(path):
    with np.load(path,allow_pickle=False)as z:return {k:z[k]for k in z.files}


def ratio(mask,where):
    return float(np.count_nonzero(mask&where)/np.count_nonzero(where))if np.any(where)else None


def window_selection(ids,scores,roads):
    """Same10% window budget and10% random audit for every arm, within roads."""
    take=np.zeros(len(ids),bool)
    for road in np.unique(roads):
        ordered=np.flatnonzero(roads==road)
        for offset in range(0,len(ordered),100):
            ix=ordered[offset:offset+100]
            selected,_,_=select_supported_review(ids[ix],scores[ix],np.zeros(len(ix)),
                np.zeros(len(ix),int),math.ceil(len(ix)*.1),beta=0,balanced_floor=0,
                audit_fraction=.1,information_fraction=0,information_mode='pointwise',seed=301201)
            take[ix[selected]]=True
    return take


def metrics(take,data,target):
    critical=target['error_targets'][:,[0,2]].astype(bool).any(1)
    normal=normal_mask(target)
    def subset(where):
        known=normal&where;errors=critical&where;chosen=take&where
        fn=target['near']['false_negative']&where;fp=target['near']['false_positive']&where
        offroad=target['offroad']['false_positive']&where
        far_only=target['far']['error']&~critical&where
        return dict(rows=int(where.sum()),selected=int(chosen.sum()),critical_rows=int(errors.sum()),
            normal_rows=int(known.sum()),unknown_rows=int((where&~critical&~normal).sum()),
            critical_recall=ratio(take,errors),critical_precision=ratio(critical,chosen),
            normal_request_rate=ratio(take,known),near_FN_rows=int(fn.sum()),near_FP_rows=int(fp.sum()),
            offroad_FP_rows=int(offroad.sum()),near_FN_recall=ratio(take,fn),
            near_FP_recall=ratio(take,fp),offroad_FP_recall=ratio(take,offroad),
            far_only_rows=int(far_only.sum()),far_only_recall=ratio(take,far_only))
    night=np.isin(data['hour'],[17,19,23,1,3,5])
    out=dict(overall=subset(np.ones(len(take),bool)),dark_clock=subset(night),
        bright_clock=subset(~night),
        low_GT_support=subset(target['whole_gt_pixels']<100),
        supported_GT=subset(target['whole_gt_pixels']>=100),
        by_hour={str(h):subset(data['hour']==h)for h in np.unique(data['hour'])},
        by_road={str(r):subset(data['site']==r)for r in np.unique(data['site'])},
        by_weather={str(w):subset(data['weather']==w)for w in np.unique(data['weather'])})
    recalls=[r['critical_recall']for r in out['by_road'].values()if r['critical_recall']is not None]
    out['critical_road_macro_recall']=float(np.mean(recalls))if recalls else None
    return out


def summary(score,request,data,target):
    chosen=window_selection(data['ids'],score,data['site'])
    return dict(pointwise=metrics(request,data,target),budget=metrics(chosen,data,target))


def medoids(root):
    spec=json.loads((root/'complete.json').read_text());result=[]
    for view in sorted({r['view']for r in spec['records']}):
        for k in sorted({r['k']for r in spec['records']}):
            entries=[r for r in spec['records']if r['view']==view and r['k']==k]
            aris=spec['fitting_seed_stability_ARI'][view+'_k'+str(k)]
            stability=np.zeros((len(entries),len(entries)));j=0
            for left in range(len(entries)):
                for right in range(left+1,len(entries)):
                    stability[left,right]=stability[right,left]=aris[j];j+=1
            chosen=int(stability.sum(1).argmax())
            result.append(dict(name=entries[chosen]['name'],root=root/entries[chosen]['name'],
                fitting_seed_ARI=aris,view=view,k=k,seed=entries[chosen]['seed']))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['inputs','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    repo=Path(__file__).resolve().parents[3]
    implementation={str(path.relative_to(repo)):sha256_file(path)for path in [Path(__file__),
        *[repo/'src/quality_estimation'/name for name in ['compact_environment.py','compact_iou_policy.py',
        'spatial_gp.py','region_feature_views.py','coherent_visibility.py','tolerant_review.py','review_target_registry.py']]]}
    if a.output.exists():raise ValueError('preserve development comparisons')
    spec=json.loads(a.inputs.read_text());model=SupportAwareReview(spec['reference_bundle'])
    recording=json.loads(Path(spec['recording_policy']).read_text())
    if recording['bundle_manifest_sha256']!=sha256_file(model.root/'bundle_manifest.json'):
        raise ValueError('guard gate does not belong to the fixed reference GP bundle')
    if model.kind!='GP'or model.error_kind!='GP':raise ValueError('fixed GP quality/error pair required')
    quality_model=model.model;error_model=model.errors
    for key,columns in [('quality_model',model.quality_columns),('error_model',model.error_columns)]:
        if key not in spec:continue
        gp=SpatialQualityGP.load(spec[key]);validate_model_perception(gp,model.spec)
        if gp.feature_names_.tolist()!=columns:raise ValueError('secondary GP changed frozen49/69 column order')
        if str(gp.profile_version_)!=model.profile.version or str(gp.regions_sha256_)!=model.profile.regions_sha256:
            raise ValueError('secondary GP changed camera geometry')
        if key=='quality_model':
            if gp.target_names_.tolist()!=['whole_frame_lane_iou']:raise ValueError('whole-frame target changed')
            quality_model=gp
        else:
            definition=spec['error_target_definition']
            from quality_estimation.review_target_registry import validate_definition
            validate_definition(definition)
            if gp.target_names_.tolist()!=definition['error_target_names']:raise ValueError('secondary GP targets differ')
            error_model=gp
    data={};target={};raw={};pred={};schemas={}
    near_reference_min=float(spec.get('minimum_visible_near_reference',0))
    near_areas=np.array([np.count_nonzero(model.profile.small==model.profile.region_names.index(n))
        for n in ['near_left','near_right']],float)
    a.output.mkdir(parents=True);(a.output/'predictions').mkdir()
    (a.output/'inputs.json').write_bytes(a.inputs.read_bytes())
    for role,entry in spec['datasets'].items():
        if 'confirmation'in role:raise ValueError('prospective confirmation forbidden in development comparison')
        pack=Path(entry['pack']);receipt=json.loads(pack.with_suffix('.json').read_text())
        validate_pack_perception(receipt,model.identity,'model_state_dict')
        if receipt['sha256']!=sha256_file(pack):raise ValueError('feature pack changed')
        index_path=Path(entry['index']);index=json.loads(index_path.read_text())
        if receipt['index_sha256']!=sha256_file(index_path):raise ValueError('feature/index receipt differs')
        rows=index[entry['index_key']]['rows']
        if entry.get('required_role')and any(r.get('adaptation_role')!=entry['required_role']for r in rows):
            raise ValueError('held-out/adaptation roles changed')
        schema=json.loads(Path(entry['schema']).read_text());schemas[role]=schema
        if receipt['schema_sha256']!=sha256_file(Path(entry['schema'])):
            raise ValueError('feature schema changed')
        if receipt.get('rgb_input_transform')!=model.spec.get('training_rgb_input_transform'):
            raise ValueError('quality model and source camera encoding differ')
        d=data[role]=load(pack);tpath=Path(entry['target']);t=load(tpath)
        treceipt=json.loads(tpath.with_suffix('.json').read_text())
        if treceipt['sha256']!=sha256_file(tpath)or treceipt['perception_identity']!=model.identity:
            raise ValueError('target bytes/perception differ')
        if (d['ids'].tolist()!=[r['sample_id']for r in rows]
                or not np.array_equal(d['ids'],t['ids'])
                or not np.array_equal(d['input_pixel_sha256'],t['input_pixel_sha256'])):
            raise ValueError('feature/target/source IDs or encoded pixels differ')
        if entry.get('required_role')=='calibration'and role not in['calibration','old_calibration']:
            raise ValueError('Cal cannot be renamed as Dev')
        target[role]=targets_for_pack(t,spec['target_recipe']);raw[role]=tolerant_targets(t['stats_r1'])
        q,qs=quality_model.predict(feature_matrix(d,schema,model.quality_columns))
        error,cov=error_model.predict(feature_matrix(d,schema,model.error_columns),observation=False)
        pred[role]=dict(q=np.clip(q[:,0],0,1),quality_SD=np.sqrt(np.maximum(qs[:,0,0],1e-6)),
            error=error,utility=error@model.weights,
            deployed_utility=(error@model.weights if error_model is model.errors else
                model.errors.predict_mean(feature_matrix(d,schema,model.error_columns))@model.weights),
            lane_fraction=feature_matrix(d,schema,['global.lane_fraction'])[:,0],
            near_pixels=feature_matrix(d,schema,['near_left.lane_fraction','near_right.lane_fraction'])@near_areas)
        np.savez_compressed(a.output/'predictions'/(role+'.npz'),ids=d['ids'],**pred[role])
        print('PREDICTED',role,len(q),flush=True)
    if set(spec['datasets'])-{'calibration','development','old_calibration','old_development'}:
        raise ValueError('explicit development roles only')
    if not {'calibration','development'}.issubset(data):raise ValueError('new Cal and Dev required')
    if set(data['calibration']['site'])&set(data['development']['site']):
        raise ValueError('Cal and Dev road memberships overlap')
    contexts=medoids(Path(spec['environment_models']));envs={};context_reports={}
    for entry in contexts:
        env=CompactSceneEnvironment(entry['root']);name=entry['name'];envs[name]={};report={}
        for role,d in data.items():
            values=feature_matrix(d,schemas[role],env.columns);e=env.predict(values);envs[name][role]=e
            # Clock strata are an audit surrogate, not physical appearance truth.
            clock=np.where(np.isin(d['hour'],[7,9,11,13,15]),2,
                np.where(np.isin(d['hour'],[5,6,17,18]),1,0))
            supported_normal=normal_mask(target[role])&(target[role]['whole_gt_pixels']>=100)
            supported_normal&=target[role]['near']['gt_pixels']>=near_reference_min
            group_report={}
            for group in range(env.spec['k']):
                take=e['environment_cluster']==group;ref=take&supported_normal
                group_report[str(group)]=dict(rows=int(take.sum()),reference_normals=int(ref.sum()),
                    roads=int(len(np.unique(d['site'][take]))),
                    clock_counts={str(h):int((take&(d['hour']==h)).sum())for h in np.unique(d['hour'])},
                    weather_counts={str(w):int((take&(d['weather']==w)).sum())for w in np.unique(d['weather'])},
                    normal_raw_IoU_quantiles=np.quantile(d['y'][ref],[.05,.1,.5,.9]).tolist()if ref.any()else None,
                    normal_pred_IoU_quantiles=np.quantile(pred[role]['q'][ref],[.05,.1,.5,.9]).tolist()if ref.any()else None,
                    RGB_brightness_mean=float(e['observed_illumination'][take].mean())if take.any()else None)
            report[role]=dict(groups=group_report,OOD_rate=float(e['environment_ood'].mean()),
                clock_strata_AMI=float(adjusted_mutual_info_score(clock,e['environment_cluster'])),
                weather_AMI=float(adjusted_mutual_info_score(d['weather'],e['environment_cluster'])))
        context_reports[name]=dict(root=str(entry['root']),view=entry['view'],k=entry['k'],seed=entry['seed'],
            fitting_seed_ARI=entry['fitting_seed_ARI'],manifest_sha256=sha256_file(entry['root']/'environment_manifest.json'),
            evaluation=report)
    base_context=next(r['name']for r in contexts if r['view']=='illumination4'and r['k']==3)
    policies={};results={role:{}for role in data if role!='calibration'};rows=[]
    arrays={role:{}for role in results}
    cut=float(recording['entry_score'])
    c=data['calibration'];cp=pred['calibration'];ct=target['calibration']
    cn=normal_mask(ct);support=ct['whole_gt_pixels']
    if 'guard_normal_tail_rate'in spec:
        cut=max(0.,conservative_upper_cutoff(cp['utility'][cn],float(spec['guard_normal_tail_rate'])))
    support_cases=[('all_support',0.,'global_fraction'),('NNsupport',50/(320*180),'global_fraction')]
    if near_reference_min:
        support_cases.append(('near_NNsupport',0.,'near_pixels'))

    def finish_gate(gate,support_kind):
        if support_kind=='near_pixels':
            gate.update(support_mode='near_pixels',minimum_predicted_near_pixels=12.5)
        if spec.get('guard_kind')=='none':
            gate.update(guard_kind='none',scope='Explicit quality-only ablation; GP error heads are diagnostic. Error retention must be measured independently.')
        if spec.get('guard_kind')=='separate_near_offroad':
            head_rate=float(spec['head_guard_normal_tail_rate'])
            gate.update(guard_kind='separate_near_offroad',
                near_guard_cutoff=max(.01,conservative_upper_cutoff(cp['error'][cn,0],head_rate)),
                offroad_guard_cutoff=max(.01,conservative_upper_cutoff(cp['error'][cn,2],head_rate)),
                head_guard_normal_tail_rate=head_rate)
            gate['scope']='Offline supported-normal references; online RGB/NN only. Separate Cal-normal near/offroad GP guards are active. Original deployed utility-trigger retention is an independent validation question.'
        if 'moderate_guard_normal_tail_rate'in spec:
            rate=float(spec['moderate_guard_normal_tail_rate'])
            gate.update(require_GP_corroboration=True,
                moderate_near_cutoff=max(.01,conservative_upper_cutoff(cp['error'][cn,0],rate)),
                moderate_offroad_cutoff=max(.01,conservative_upper_cutoff(cp['error'][cn,2],rate)),
                moderate_guard_normal_tail_rate=rate)
        return gate

    def guard_score(pr):
        if spec.get('guard_kind')=='none':return np.full(len(pr['q']),-1e6)
        if spec.get('guard_kind')=='separate_near_offroad':
            head_rate=float(spec['head_guard_normal_tail_rate'])
            near_cut=max(.01,conservative_upper_cutoff(cp['error'][cn,0],head_rate))
            off_cut=max(.01,conservative_upper_cutoff(cp['error'][cn,2],head_rate))
            return 1+np.maximum((pr['error'][:,0]-near_cut)/.1,(pr['error'][:,2]-off_cut)/.1)
        return 1+(pr['utility']-cut)/.1

    def evaluate(name,policy=None,context=None,fixed=None,guard=True):
        for role in results:
            pr=pred[role]
            if name=='deployed_GP_guard':
                score=1+(pr['deployed_utility']-float(recording['entry_score']))/.1;request=score>=1
            elif policy is not None:
                applied=apply_iou_policy(pr['q'],pr['utility'],pr['lane_fraction'],envs[context][role],policy,error_scores=pr['error'],predicted_near_pixels=pr['near_pixels'])
                score=applied['review_rank_score'];request=applied['review_candidate']
            elif name=='clock05night07day_offline_only':
                # An oracle diagnostic for the user's hypothesis, never an
                # admissible GT-free online candidate or clustering input.
                reference=np.where(np.isin(data[role]['hour'],[1,3,5,17,19,23]),.5,.7)
                score=1+(reference-pr['q'])/.1-1e-9
                request=score>=1
            elif fixed is not None:
                score=1+(fixed-pr['q'])/.1-1e-9
                if guard:score=np.maximum(score,guard_score(pr))
                request=score>=1
            else:score=guard_score(pr);request=score>=1
            results[role][name]=summary(score,request,data[role],target[role])
            if policy is not None:
                fixed_control=dict(policy,kind='group_reference',grouping='global',groups={},common_predicted_IoU_cutoff=.7)
                same_support=apply_iou_policy(pr['q'],pr['utility'],pr['lane_fraction'],envs[context][role],fixed_control,
                    error_scores=pr['error'],predicted_near_pixels=pr['near_pixels'])
                results[role][name]['fixed07_same_support']=summary(same_support['review_rank_score'],
                    same_support['review_candidate'],data[role],target[role])
            results[role][name]['raw_radius1_pointwise']=metrics(request,data[role],raw[role])
            arrays[role][name]=score
        rec=results['development'][name];point=rec['pointwise'];budget=rec['budget']
        rows.append(dict(name=name,context=context or '',
            grouping=policy['grouping']if policy else'control',
            kind=policy['kind']if policy else'control',
            support_filter=policy['minimum_predicted_fraction']if policy else 0.,
            support_mode=policy.get('support_mode','global_fraction')if policy else'control',
            minimum_visible_near_reference=near_reference_min,
            normal_tail_rate=policy.get('normal_tail_rate')if policy else None,
            shrinkage=policy.get('shrinkage')if policy else None,
            budget_macro_recall=budget['critical_road_macro_recall'],
            budget_recall=budget['overall']['critical_recall'],
            budget_precision=budget['overall']['critical_precision'],
            point_recall=point['overall']['critical_recall'],
            dark_normal_rate=point['dark_clock']['normal_request_rate'],
            bright_normal_rate=point['bright_clock']['normal_request_rate'],
            overall_normal_rate=point['overall']['normal_request_rate'],
            point_selected=point['overall']['selected']))
        if policy is not None:policies[name]=dict(environment=context,gate=policy)

    evaluate('deployed_GP_guard')
    evaluate('pair_GP_guard')
    for tau in [.7,.5]:
        for guard in [False,True]:evaluate('IoU'+str(tau)+('_plus_guard'if guard else''),fixed=tau,guard=guard)
    evaluate('clock05night07day_offline_only')
    for grouping,entries in [('global',[dict(name=base_context)]),('appearance',[dict(name=base_context)]),('cluster',contexts)]:
        for entry in entries:
            context=entry['name']
            for rate in spec.get('gate_tail_rates',[.05,.1,.2]):
                for shrink in ([0]if grouping=='global'else[0,30,60]):
                    for support_name,fraction,support_kind in support_cases:
                        gate=fit_iou_reference(cp['q'],cn,support,envs[context]['calibration'],c['site'],
                            grouping=grouping,rate=rate,shrinkage=shrink,minimum_predicted_fraction=fraction,guard_cutoff=cut,
                            visible_near_support=ct['near']['gt_pixels'],minimum_visible_near_support=near_reference_min)
                        finish_gate(gate,support_kind)
                        name='__'.join([context,grouping,'rate'+str(rate),'shrink'+str(shrink),
                            support_name])
                        evaluate(name,gate,context)
    # A compact continuous alternative tests whether a few weighted descriptors
    # explain the normal-quality floor better than categorizing the same RGB.
    for view in ['illumination4','photometric6','road_illumination6']:
        if not any(r['view']==view and r['k']==3 for r in contexts):
            continue
        context=next(r['name']for r in contexts if r['view']==view and r['k']==3)
        env=CompactSceneEnvironment(context_reports[context]['root'])
        cal_env=envs[context]['calibration'];x=cal_env['compact_descriptors']
        use=cn&(support>=100)&(ct['near']['gt_pixels']>=near_reference_min);z=np.clip((x-env.mean)/env.scale,-4,4)
        for rate in spec.get('gate_tail_rates',[.05,.1,.2]):
            for alpha in [.01,.1]:
                linear=QuantileRegressor(quantile=rate,alpha=alpha,solver='highs').fit(z[use],cp['q'][use])
                for support_name,fraction,support_kind in support_cases:
                    gate=fit_iou_reference(cp['q'],cn,support,cal_env,c['site'],grouping='global',
                        rate=rate,minimum_predicted_fraction=fraction,guard_cutoff=cut,
                        visible_near_support=ct['near']['gt_pixels'],minimum_visible_near_support=near_reference_min)
                    gate.update(kind='linear_reference',descriptor_names=env.spec['descriptor_names'],
                        descriptor_mean=env.mean.tolist(),descriptor_scale=env.scale.tolist(),
                        coefficients=linear.coef_.tolist(),intercept=float(linear.intercept_),L1_alpha=alpha)
                    finish_gate(gate,support_kind)
                    name='__'.join([context,'linear','rate'+str(rate),'alpha'+str(alpha),support_name])
                    evaluate(name,gate,context)
    for role in arrays:np.savez_compressed(a.output/'predictions'/(role+'_all_policy_scores.npz'),**arrays[role])
    (a.output/'policies.json').write_text(json.dumps(policies,indent=2,allow_nan=False)+'\n')
    for role in data:
        good=np.isfinite(data[role]['y'])
        context_reports.setdefault('_quality',{})[role]=dict(rows=len(good),
            whole_frame_MAE=float(np.abs(pred[role]['q'][good]-data[role]['y'][good]).mean()),
            per_road_MAE={str(r):float(np.abs(pred[role]['q'][good&(data[role]['site']==r)]-
                data[role]['y'][good&(data[role]['site']==r)]).mean())for r in np.unique(data[role]['site'])})
    if any(sha256_file(repo/path)!=digest for path,digest in implementation.items()):
        raise ValueError('comparison implementation changed during the run; preserve attempt and use a new output')
    out=dict(version='compact-IoU-Dev-comparison-1',utc=datetime.now(timezone.utc).isoformat(),
        source_git=git_head(repo),implementation_sha256=implementation,
        scientific_worktree_dirty=bool(subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--','src','scripts','config','tests'],text=True).strip()),
        reference_bundle_sha256=sha256_file(model.root/'bundle_manifest.json'),
        inputs_sha256=sha256_file(a.inputs),source_sha256=sha256_file(Path(__file__)),
        protocol_sha256=spec['protocol_sha256'],target_recipe=spec['target_recipe'],
        quality_model_sha256=sha256_file(Path(spec.get('quality_model',model.root/'quality_model.npz'))),
        error_model_sha256=sha256_file(Path(spec.get('error_model',model.root/'error_model.npz'))),
        actual_guard_cutoff=cut,guard_calibrated_on_new_Cal='guard_normal_tail_rate'in spec,
        target_definition=target_definition(spec['target_recipe']),
        contexts=context_reports,results=results,summary_rows=rows,
        policy_count=len(policies),policies_sha256=sha256_file(a.output/'policies.json'),
        confirmation_accessed=False,GT_or_clock_used_online=False,
        scope='Opened development comparison. Cal-normal engineering references; raw IoU unchanged. No safety or physical-visibility certification.')
    (a.output/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    with(a.output/'comparison.csv').open('w',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print('COMPLETE',len(policies),'Cal-fitted policies on opened Dev; no final access',flush=True)


if __name__=='__main__':main()
