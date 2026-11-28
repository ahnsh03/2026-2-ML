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
            def write(name,value):
                path=root/name;path.write_text(json.dumps(value));return path
            freeze_path=write('freeze.json',freeze)
            neural=dict(source_freeze_sha256=sha256_file(freeze_path),scores={k:{}for k in freeze['perception_models']},
                selected_is_existing_parent=False,new_child_passes=False,failed_gates=['no_gain'])
            neural_path=write('neural.json',neural)
            results={n:dict(perception_identity=i,quality=dict(rows=10,defined_rows=10),
                review=dict(near_review=dict(selected_events=1,event_rows=5,selected_rows=2)),
                quality_gate=dict(passes=False),review_gate=dict(passes=False),quality_kind='GP',error_kind='RF')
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
