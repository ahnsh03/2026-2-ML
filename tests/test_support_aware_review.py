import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from common.bridge import sha256_file
from quality_estimation.perception_identity import baseline_identity
from quality_estimation.portable_forest import PortableForest
from quality_estimation.scene_environment import SceneEnvironment,PHOTO_COLUMNS
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.spatial_gp import SpatialQualityGP
from quality_estimation.spatial_identity import bind_model_perception
from quality_estimation.review_targets import ERROR_TARGET_NAMES,review_target_definition,review_target_definition_sha256
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.visibility_targets import visibility_review_definition, visibility_definition_sha256
from quality_estimation.tolerant_review import tolerant_review_definition


class SupportAwareReviewTests(unittest.TestCase):
    def fixture_v2(self, root, definition=None):
        x,e,identity=self.fixture(root)
        model=SpatialQualityGP.load(root/'error_model.npz')
        definition=visibility_review_definition() if definition is None else definition
        model.target_names_=np.array(definition['error_target_names'])
        (root/'error_model.npz').unlink();model.save(root/'error_model.npz')
        hashes={p.name:sha256_file(p)for p in root.glob('*.npz')}
        for name in ['policy.json','calibration.json']:
            path=root/name;doc=json.loads(path.read_text());doc['model_sha256']=hashes
            if name=='policy.json':doc['information_fraction']=0.
            path.write_text(json.dumps(doc))
        target_sha=visibility_definition_sha256(definition)
        gate=dict(version='RGB-conditioned-review-gate-1',grouping='global',
                  global_entry_score=.5,groups={},near_override=False,
                  near_override_cutoff=None,perception_identity=identity,
                  error_model_sha256=sha256_file(root/'error_model.npz'),
                  environment_manifest_sha256=sha256_file(root/'environment/environment_manifest.json'),
                  target_definition_sha256=target_sha)
        gate['utility_weights']=[1.,.25,.5]
        (root/'review_conditioning.json').write_text(json.dumps(gate))
        path=root/'bundle_manifest.json';spec=json.loads(path.read_text())
        spec.update(version='support-aware-review-bundle-2',review_target_definition=definition,
                    review_target_definition_sha256=target_sha,review_conditioning_file='review_conditioning.json')
        spec['artifact_sha256']={str(p.relative_to(root)):sha256_file(p)for p in root.rglob('*')
                                if p.is_file()and p!=path}
        path.write_text(json.dumps(spec));return x,e,identity

    def test_visibility_bundle_applies_context_ratio_without_changing_quality(self):
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);x,e,_=self.fixture_v2(root);model=SupportAwareReview(root)
            result=model.predict(x,e);raw=model.errors.predict(x,observation=False)[0]@model.weights
            np.testing.assert_allclose(result['review_score'],raw/.5)
            expected=model.model.predict(x)[0][:,0]
            np.testing.assert_allclose(result['estimated_iou'],np.clip(expected,0,1))
            self.assertTrue(result['contextual_review_enabled'].all())
            self.assertFalse(result['review_score_is_probability'].any())
            for i in range(0,len(x),6):
                small=model.predict(x[i:i+6],e[i:i+6])
                np.testing.assert_allclose(small['review_score'],result['review_score'][i:i+6],atol=1e-9)

    def test_conditional_gate_rejects_changed_environment_semantics(self):
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);self.fixture_v2(root)
            path=root/'environment/environment_manifest.json';env=json.loads(path.read_text())
            env['minimum_weather_confidence']=.1;path.write_text(json.dumps(env))
            path=root/'bundle_manifest.json';spec=json.loads(path.read_text())
            spec['artifact_sha256']['environment/environment_manifest.json']=sha256_file(root/'environment/environment_manifest.json')
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'environment mapping'):SupportAwareReview(root)

    def test_tolerant_target_bundle_uses_the_same_online_features_without_gt(self):
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary)
            x,e,_=self.fixture_v2(root,tolerant_review_definition(1,'continuous_severity'))
            review=SupportAwareReview(root)
            result=review.predict(x,e)
            self.assertEqual(review.errors.target_names_.tolist(),
                ['near_tolerant_deficit','far_tolerant_deficit','offroad_tolerant_fp_deficit'])
            self.assertTrue(np.isfinite(result['review_score']).all())
            self.assertTrue(result['contextual_review_enabled'].all())

    def test_coherent_visibility_bundle_needs_only_runtime_rgb_and_prediction_features(self):
        from quality_estimation.coherent_visibility import definition
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);x,e,_=self.fixture_v2(root,definition(16))
            model=SupportAwareReview(root);result=model.predict(x,e)
            self.assertTrue(np.isfinite(result['review_score']).all())
            self.assertFalse(result['review_score_is_probability'].any())
            model.verify_unchanged()
            self.assertEqual(model.error_names,definition(16)['error_target_names'])
            path=root/'bundle_manifest.json';spec=json.loads(path.read_text())
            changed=spec['review_target_definition'];changed['minimum_seed_fraction']=.9
            spec['review_target_definition_sha256']=visibility_definition_sha256(changed)
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'canonical recipe'):SupportAwareReview(root)

    def test_component_review_is_gt_free_batch_invariant_and_cannot_load_online(self):
        from quality_estimation.component_review import ComponentReview,load_frozen_review
        from quality_estimation.component_quality import FEATURES,aggregate_component_GP
        from quality_estimation.coherent_visibility import definition
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);x,e,identity=self.fixture(root)
            original=SupportAwareReview(root);fn=SpatialQualityGP.load(root/'error_model.npz')
            fn.target_names_=np.array(['near_coherent_FN','far_coherent_FN','offroad_FP']);fn.save(root/'FN_model.npz')
            rng=np.random.default_rng(301130);cx=rng.normal(size=(len(x),len(FEATURES)))
            fp=SpatialQualityGP().fit(cx,np.linspace(.1,.3,len(x))[:,None])
            fp.feature_names_=np.array(FEATURES);fp.target_names_=np.array(['near_component_unmatched_prediction_fraction_r1'])
            fp.profile_version_=fn.profile_version_;fp.regions_sha256_=fn.regions_sha256_
            bind_model_perception(fp,identity,original.spec['perception_weights']);fp.save(root/'component_FP_model.npz')
            gate=dict(version='RGB-conditioned-review-gate-1',grouping='global',groups={},
                global_entry_score=.5,near_override=False,near_override_cutoff=None)
            policy=dict(version='offline-component-review-policy-1',FN_utility_weights=[1.,0.,.5],
                FP_LCB_beta=1.645,FP_severity_floor=.2,gates=dict(FN=gate,FP=gate))
            (root/'policy.json').write_text(json.dumps(policy))
            spec=dict(version='offline-component-review-bundle-1',candidate_use='offline_only',
                perception_identity=identity,checkpoint_sha256=identity['checkpoint_sha256'],perception_weights=original.spec['perception_weights'],
                profile=original.profile.version,regions_sha256=original.profile.regions_sha256,
                review_target_definition=definition(16),review_target_definition_sha256=visibility_definition_sha256(definition(16)),
                quality_columns=original.quality_columns,FN_columns=original.error_columns,
                ordered_features=original.columns,artifact_sha256={str(p.relative_to(root)):sha256_file(p)
                    for p in root.rglob('*')if p.is_file()and p.name!='bundle_manifest.json'})
            (root/'bundle_manifest.json').write_text(json.dumps(spec));model=ComponentReview(root)
            component=dict(X=cx,areas=np.full(len(x),60),offsets=np.arange(len(x)+1))
            result=model.predict(x,e,components=component)
            np.testing.assert_array_equal(result['estimated_iou'],original.model.predict(x)[0][:,0].clip(0,1))
            reference=aggregate_component_GP(fp,cx[:1],np.array([60]),uncertainty=True)
            self.assertAlmostEqual(result['component_FP_latent_sd'][0],reference['FP_fraction_latent_sd'])
            for i in range(len(x)):
                one=model.predict(x[i:i+1],e[i:i+1],components=dict(X=cx[i:i+1],areas=np.array([60]),offsets=np.array([0,1])))
                np.testing.assert_allclose(one['review_score'],result['review_score'][i:i+1],rtol=0,atol=1e-9)
            with self.assertRaisesRegex(ValueError,'no online trigger validation'):
                load_frozen_review(dict(kind='component_offline',bundle=str(root)),scope='online_if_validated')
            with self.assertRaisesRegex(ValueError,'unknown support-aware bundle'):SupportAwareReview(root)
            with self.assertRaisesRegex(ValueError,'aligned bounded'):
                model.predict(x,e,components=dict(component,offsets=np.zeros(len(x)+1,int)))

    def test_context_gate_rejects_a_reweighted_utility_even_if_file_hashes_are_updated(self):
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);self.fixture_v2(root)
            path=root/'policy.json';policy=json.loads(path.read_text())
            policy['utility_weights']=[1.,0.,.5];path.write_text(json.dumps(policy))
            path=root/'bundle_manifest.json';spec=json.loads(path.read_text())
            spec['artifact_sha256']['policy.json']=sha256_file(root/'policy.json')
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'review weights'):SupportAwareReview(root)

    def test_context_gate_records_calibration_normality_separately_from_gp_targets(self):
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);self.fixture_v2(root)
            path=root/'review_conditioning.json';gate=json.loads(path.read_text())
            normal=tolerant_review_definition(1,'binary_events')
            gate.update(calibration_normal_target_definition=normal,
                        calibration_normal_target_definition_sha256=visibility_definition_sha256(normal))
            def write_gate():
                path.write_text(json.dumps(gate));manifest=root/'bundle_manifest.json'
                spec=json.loads(manifest.read_text())
                spec['artifact_sha256']['review_conditioning.json']=sha256_file(path)
                manifest.write_text(json.dumps(spec))
            write_gate();SupportAwareReview(root)
            normal['support_pixels']=5
            gate['calibration_normal_target_definition_sha256']=visibility_definition_sha256(normal)
            write_gate()
            with self.assertRaisesRegex(ValueError,'normal-target definition'):SupportAwareReview(root)

    def test_visibility_bundle_rejects_unrecorded_target_change(self):
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);self.fixture_v2(root);path=root/'bundle_manifest.json';spec=json.loads(path.read_text())
            spec['review_target_definition']['visibility_proxy']['contrast']=.9
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'target definition'):SupportAwareReview(root)

    def test_new_bundles_reject_a_different_supported_error_definition(self):
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);self.fixture(root,'RF');path=root/'bundle_manifest.json';spec=json.loads(path.read_text())
            spec.update(review_target_definition=review_target_definition(),review_target_definition_sha256=review_target_definition_sha256())
            path.write_text(json.dumps(spec));SupportAwareReview(root)
            spec['review_target_definition']['correct_fraction']=.7;path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'target definition'):SupportAwareReview(root)
    def fixture(self,root,error_kind='GP'):
        rng=np.random.default_rng(7);x=rng.uniform(0,1,(36,2));hist=rng.uniform(0,1,(36,4));raw=rng.uniform(0,1,(36,8))
        env=root/'environment';env.mkdir();profile=SpatialProfile.load();cols=['hood.intensity','near_left.lane_fraction']
        hcols=['rgb_hist_'+str(i)for i in range(4)];identity=dict(baseline_identity(),kind='adaptation',checkpoint_sha256='a'*64,adaptation_run_sha256='b'*64)
        context=dict(profile=profile.version,regions_sha256=profile.regions_sha256)
        for name,count in [('weather',6),('lighting',3),('presence',2)]:
            model=RandomForestClassifier(n_estimators=3,max_depth=3,random_state=4).fit(hist,np.arange(len(x))%count)
            PortableForest.from_sklearn(model,hcols,context).save(env/(name+'.npz'))
        np.savez(env/'transforms.npz',hist_mean=np.zeros(4),hist_scale=np.ones(4),pca_mean=np.zeros(4),
                 pca_components=np.eye(4),pca_variance=np.ones(4),photo_mean=np.zeros(4),photo_scale=np.ones(4),illumination_edges=[.2,.6])
        np.savez(env/'centers.npz',centers=np.zeros((2,11)),active=np.arange(11))
        def write(path,value):path.write_text(json.dumps(value))
        write(env/'environment_manifest.json',dict(version='rgb-scene-environment-1',representation='prob11',ordered_features=hcols+PHOTO_COLUMNS,
            classifier_ordered_features=hcols,**context,cluster_distance_limits={'0':10.,'1':10.},minimum_weather_confidence=0.,minimum_presence_confidence=0.,
            artifact_sha256={p.name:sha256_file(p)for p in env.iterdir()}))
        def gp(path,y,names):
            model=SpatialQualityGP().fit(x,y);model.feature_names_=np.array(cols);model.target_names_=np.array(names)
            model.profile_version_=np.array(profile.version);model.regions_sha256_=np.array(profile.regions_sha256)
            bind_model_perception(model,identity,'model_state_dict');model.save(path)
        gp(root/'quality_model.npz',.3+.6*x[:,0],['whole_frame_lane_iou'])
        y=np.c_[x[:,0]>.5,x[:,1]>.5,x[:,0]<.2].astype(float)
        if error_kind=='GP':gp(root/'error_model.npz',y,list(ERROR_TARGET_NAMES))
        else:
            for j,target in enumerate(ERROR_TARGET_NAMES):
                model=RandomForestRegressor(n_estimators=3,random_state=4).fit(x,y[:,j])
                PortableForest.from_sklearn(model,cols,dict(context,checkpoint_sha256=identity['checkpoint_sha256'],perception_identity=identity,perception_weights='model_state_dict',target=target)).save(root/f'error_model_{j}.npz')
        hashes={p.name:sha256_file(p)for p in root.glob('*.npz')}
        write(root/'calibration.json',dict(perception_identity=identity,model_sha256=hashes,signed_quality_residuals=[-.2,0.,.2],interval_residual_bounds=[-.2,.2]))
        write(root/'policy.json',dict(perception_identity=identity,model_sha256=hashes,mode='supported_utility',grouping='global',beta=0.,balanced_floor=0.,
            information_fraction=.1 if error_kind=='GP'else 0.,information_mode='conditional',audit_fraction=.1,utility_weights=[1.,.25,.5],adopted=False))
        write(root/'bundle_manifest.json',dict(version='support-aware-review-bundle-1',perception_identity=identity,perception_weights='model_state_dict',
            checkpoint_sha256=identity['checkpoint_sha256'],**context,quality_kind='GP',error_kind=error_kind,quality_columns=cols,error_columns=cols,
            ordered_features=cols,artifact_sha256={str(p.relative_to(root)):sha256_file(p)for p in root.rglob('*')if p.is_file()}))
        return x,np.c_[hist,raw],identity

    def test_mixed_models_and_gp_are_batch_invariant_without_gt(self):
        for kind in ['GP','RF']:
            with self.subTest(kind=kind),tempfile.TemporaryDirectory()as temporary:
                root=Path(temporary);x,e,identity=self.fixture(root,kind);review=SupportAwareReview(root,perception_identity=identity)
                full=review.predict(x,e);parts=[review.predict(x[i:i+6],e[i:i+6])for i in range(0,len(x),6)]
                for name in full:np.testing.assert_allclose(full[name],np.concatenate([p[name]for p in parts]),atol=1e-9)
                self.assertFalse(full['review_score_is_probability'].any());self.assertEqual(full['error_task_scores'].shape,(36,3))
                ids=np.array([str(i)for i in range(len(x))]);chosen,_,details=review.select_with_features(ids,full,20,x)
                self.assertEqual(len(set(chosen)),20);self.assertEqual(details['random_audit_slots'],2)
                self.assertEqual(details['information_slots'],2 if kind=='GP'else 0)

    def test_changed_model_identity_or_environment_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);_,_,identity=self.fixture(root)
            with self.assertRaisesRegex(ValueError,'pair differs'):SupportAwareReview(root,perception_identity=dict(identity,checkpoint_sha256='c'*64))
            with (root/'environment/centers.npz').open('ab')as f:f.write(b'changed')
            with self.assertRaisesRegex(ValueError,'artifact changed'):SupportAwareReview(root)

    def test_conditional_audit_cannot_silently_drop_features(self):
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);x,e,_=self.fixture(root);review=SupportAwareReview(root)
            with self.assertRaisesRegex(ValueError,'requires feature'):review.select(np.array([str(i)for i in range(len(x))]),review.predict(x,e),20)

    def test_environment_rejects_invalid_feature_order_and_nonfinite_rgb(self):
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);_,e,_=self.fixture(root);env=SceneEnvironment(root/'environment')
            with self.assertRaises(ValueError):env.predict(np.full(e.shape,np.nan))
            path=root/'environment/environment_manifest.json';spec=json.loads(path.read_text());spec['ordered_features']=spec['ordered_features'][::-1];path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'feature order'):SceneEnvironment(root/'environment')

    def test_state_dictionary_cannot_change_under_same_checkpoint_identity(self):
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);self.fixture(root,'RF');path=root/'bundle_manifest.json';spec=json.loads(path.read_text())
            spec['perception_weights']='ema_state_dict';path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError,'weight state'):SupportAwareReview(root)


if __name__=='__main__':unittest.main()
