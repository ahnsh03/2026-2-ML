import unittest
import torch
from quality_estimation.retrain_streaming import adaptation_criterion
from twinlite_morai import MaskedTwinLiteLoss, ROAD_MARKING_TASK


class AdaptationObjectiveTest(unittest.TestCase):
    def test_historical_objective_is_numerically_unchanged(self):
        torch.manual_seed(31)
        outputs={'drivable':torch.randn(2,2,4,6),'road_marking':torch.randn(2,4,4,6)}
        targets={'drivable':torch.randint(2,(2,4,6)),'road_marking':torch.randint(4,(2,4,6))}
        valid=torch.ones(2,4,6,dtype=torch.bool)
        a=adaptation_criterion({})(outputs,targets,valid)
        b=MaskedTwinLiteLoss(task_spec=ROAD_MARKING_TASK)(outputs,targets,valid)
        self.assertEqual(set(a),set(b))
        for key in a:self.assertTrue(torch.equal(a[key],b[key]),key)

    def test_recorded_intervention_has_finite_training_gradients(self):
        model=adaptation_criterion({'loss_kwargs':{'road_marking_tversky_alpha':.5,
             'road_marking_class_weights':[.5,1.,1.,1.]}})
        outputs={'drivable':torch.zeros(1,2,4,6,requires_grad=True),
                 'road_marking':torch.zeros(1,4,4,6,requires_grad=True)}
        targets={'drivable':torch.ones(1,4,6,dtype=torch.long),
                 'road_marking':torch.ones(1,4,6,dtype=torch.long)}
        loss=model(outputs,targets,torch.ones(1,4,6,dtype=torch.bool))['loss']
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for value in outputs.values():
            self.assertTrue(torch.isfinite(value.grad).all())
            self.assertGreater(float(value.grad.abs().sum()),0.)

    def test_invalid_loss_settings_fail_before_training(self):
        for value in [{'unknown':1},{'road_marking_tversky_alpha':float('nan')},
                      {'road_marking_tversky_alpha':True},{'road_marking_tversky_alpha':1.1},
                      {'road_marking_class_weights':[1,1,float('inf'),1]},
                      {'drivable_weight':0}]:
            with self.subTest(value=value),self.assertRaises(ValueError):
                adaptation_criterion({'loss_kwargs':value})


if __name__=='__main__':unittest.main()
