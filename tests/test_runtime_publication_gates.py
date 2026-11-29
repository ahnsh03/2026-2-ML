import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from common.bridge import sha256_file
from scripts.experiments.final_cycle_20261129.decide_adoption import choose
from scripts.experiments.final_cycle_20261129.publish_runtime import main
from scripts.experiments.final_cycle_20261129.report import validate


class RuntimePublicationGateTests(unittest.TestCase):
    def test_neural_only_promotion_preserves_the_existing_online_catalog(self):
        module='scripts.experiments.final_cycle_20261129.publish_runtime'
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);(root/'config').mkdir();(root/'models/online').mkdir(parents=True)
            registry=root/'config/perception_releases.json'
            registry.write_text(json.dumps(dict(active_development_version='parent',releases={})))
            catalog=root/'models/catalog.json';catalog.write_text('previous catalog bytes')
            online=root/'models/online/current.json';online.write_text('previous online bytes')
            ready=root/'selected.json';ready.write_text(json.dumps(dict(perception_run='verified-child',perception_identity='child')))
            freeze_path=root/'freeze.json';freeze_path.write_text('{}')
            freeze=dict(primary_review_name='primary',parent_review_name='parent_r2',
                models_ready_sha256=sha256_file(ready),
                perception_models=dict(selected=dict(perception_identity='child'),parent_r2=dict(perception_identity='parent')),
                review_candidates=[],recording_policies={})
            neural=dict(selected_is_existing_parent=False,new_child_passes=True,failed_gates=[])
            review=dict(results={name:dict(quality_gate=dict(passes=False),review_gate=dict(passes=False))
                for name in ['primary','parent_r2']})
            decision=dict(choose(freeze,neural,review),source_freeze_sha256=sha256_file(freeze_path))
            decision_path=root/'decision.json';decision_path.write_text(json.dumps(decision))
            output=root/'receipt.json'
            arguments=['publish_runtime','--repo',str(root),'--freeze',str(freeze_path),'--neural','unused',
                '--review','unused','--decision',str(decision_path),'--selected-ready',str(ready),
                '--parent-ready','unused','--runtime-version','final-example','--output',str(output)]
            with patch.object(sys,'argv',arguments),patch(module+'.validate_reports',return_value=(freeze,neural,review,decision)),\
                    patch(module+'.identity_from_adaptation',return_value='child'),\
                    patch(module+'.ensure_perception',return_value=('new-development','models/perception/new-development')):
                main()
            self.assertEqual(json.loads(registry.read_text())['active_development_version'],'new-development')
            self.assertEqual(catalog.read_text(),'previous catalog bytes')
            self.assertEqual(online.read_text(),'previous online bytes')
            self.assertTrue(json.loads(output.read_text())['online_runtime_unchanged'])

    def test_a_changed_acceptance_flag_cannot_publish_failed_heads(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory)
            freeze=dict(primary_review_name='primary',parent_review_name='parent_r2',
                perception_models=dict(selected=dict(perception_identity='child'),parent_r2=dict(perception_identity='parent')),
                review_candidates=[dict(name=n,bundle=n,bundle_manifest_sha256=n,perception_identity=i)
                    for n,i in [('primary','child'),('parent_r2','parent')]],
                recording_policies={n:dict(path=n,sha256=n)for n in ['primary','parent_r2']})
            freeze['gates']=dict(
                neural=dict(minimum_new_link_macro_iou_gain=.003,minimum_nonworse_link_fraction=2/3,
                    maximum_any_new_link_iou_drop=.03,supported_near_event_rate_max_increase=.01),
                review=dict(minimum_near_error_support=20,minimum_error_roads=2,
                    minimum_utility_recall_ratio_vs_random=1.25,minimum_near_error_road_macro_recall_gain_vs_random=.02),
                quality=dict(maximum_macro_mae_increase_vs_parent_pipeline=.01,minimum_interval90_macro_coverage=.8))
            def write(name,value):
                path=root/name;path.write_text(json.dumps(value));return path
            freeze_path=write('freeze.json',freeze)
            score=dict(marked_macro=.7,marked_by_segment={'a':.7,'b':.7},
                image_band_errors=dict(near=dict(supported_error_frame_rate=.2)))
            neural=dict(source_freeze_sha256=sha256_file(freeze_path),scores={k:score for k in freeze['perception_models']},
                selected_is_existing_parent=False,new_child_passes=False,failed_gates=['minimum_independent_iou_gain'],
                marked_macro_gain=0.,marked_link_deltas={'a':0.,'b':0.})
            neural_path=write('neural.json',neural)
            results={n:dict(perception_identity=i,quality=dict(rows=10,defined_rows=10),
                review=dict(near_review=dict(selected_events=1,event_rows=5,selected_rows=2),
                    near_error_positives=5,near_error_positive_roads=2,utility_recall=.1,near_error_road_macro=.1),
                random100_mean=dict(utility_recall=.1,near_error_road_macro=.1),
                supported_quality_macro_mae=.05,supported_interval90_macro_coverage=.1,
                quality_gate=dict(passes=False,failed_gates=['interval90_coverage']),
                review_gate=dict(passes=False,failed_gates=['insufficient_near_error_support','utility_recall_vs_random','near_error_segment_recall_vs_random']),quality_kind='GP',error_kind='RF')
                for n,i in [('primary','child'),('parent_r2','parent')]}
            review=dict(confirmation_freeze_sha256=sha256_file(freeze_path),results=results)
            review_path=write('review.json',review)
            decision=dict(choose(freeze,neural,review),source_freeze_sha256=sha256_file(freeze_path),
                source_neural_report_sha256=sha256_file(neural_path),source_review_report_sha256=sha256_file(review_path))
            decision_path=write('decision.json',decision)
            validate(freeze_path,neural_path,review_path,decision_path)
            decision['new_online_pipeline_accepted']=True
            decision_path=write('decision.json',decision)
            with self.assertRaisesRegex(ValueError,'differs from the assessment gates'):
                validate(freeze_path,neural_path,review_path,decision_path)
            arguments=['publish_runtime','--repo',str(root),'--freeze',str(freeze_path),'--neural',str(neural_path),
                '--review',str(review_path),'--decision',str(decision_path),
                '--selected-ready',str(root/'unused-selected'),'--parent-ready',str(root/'unused-parent'),
                '--runtime-version','must-not-exist','--output',str(root/'publication.json')]
            with patch.object(sys,'argv',arguments):
                with self.assertRaisesRegex(ValueError,'differs from the assessment gates'):main()
            self.assertFalse((root/'models').exists())


if __name__=='__main__':unittest.main()
