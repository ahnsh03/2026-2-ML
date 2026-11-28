import unittest
from scripts.experiments.final_cycle_20261129.decide_adoption import choose


class FinalAdoptionHierarchyTests(unittest.TestCase):
    def fixture(self):
        candidates=[dict(name=name,bundle=name,bundle_manifest_sha256=name,perception_identity=identity)
            for name,identity in [('primary','child'),('parent_r2','parent'),('RF_only','child')]]
        freeze=dict(primary_review_name='primary',parent_review_name='parent_r2',review_candidates=candidates,
            perception_models=dict(selected=dict(perception_identity='child'),parent_r2=dict(perception_identity='parent')),
            recording_policies={name:dict(path=name,sha256=name)for name in ['primary','parent_r2']})
        results={name:dict(review_gate=dict(passes=True),quality_gate=dict(passes=True),quality_kind='GP',error_kind='RF')
                 for name in ['primary','parent_r2','RF_only']}
        neural=dict(selected_is_existing_parent=False,new_child_passes=True,failed_gates=[])
        return freeze,neural,dict(results=results)
    def test_rejected_primary_cannot_be_replaced_with_a_better_test_control(self):
        f,n,r=self.fixture();r['results']['primary']['review_gate']['passes']=False
        chosen=choose(f,n,r)
        self.assertEqual(chosen['online_review_name'],'parent_r2')
        self.assertEqual(chosen['online_perception_identity'],'parent')
        self.assertTrue(chosen['neural_development_promotion'])
    def test_failed_neural_update_never_deploys_its_otherwise_passing_review_head(self):
        f,n,r=self.fixture();n.update(new_child_passes=False,failed_gates=['retention'])
        self.assertEqual(choose(f,n,r)['online_review_name'],'parent_r2')
    def test_failed_parent_gate_retains_existing_runtime_without_faking_new_acceptance(self):
        f,n,r=self.fixture()
        for result in r['results'].values():result['quality_gate']['passes']=False
        chosen=choose(f,n,r)
        self.assertFalse(chosen['new_online_pipeline_accepted'])
        self.assertIsNone(chosen['online_review_name'])
        self.assertEqual(chosen['fallback'],'previously_confirmed_r2_runtime_only')


if __name__=='__main__':unittest.main()
