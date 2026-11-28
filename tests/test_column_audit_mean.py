import unittest
import numpy as np
from quality_estimation.spatial_gp import SpatialQualityGP
from scripts.experiments.final_cycle_20261129.audit_columns import gp_mean


class ColumnAuditMeanTests(unittest.TestCase):
    def test_mean_only_diagnostic_matches_full_multitask_posterior(self):
        rng=np.random.default_rng(12);x=rng.normal(size=(36,5));x[:,2]=1
        y=1/(1+np.exp(-np.c_[np.sin(x[:,0]),x[:,1]**2,x[:,3]-x[:,4]]))
        for kernel in ['isotropic','additive']:
            model=SpatialQualityGP(kernel_mode=kernel,feature_groups=['rgb','rgb','rgb','prediction','prediction']).fit(x,y)
            expected=model.predict(x[:9])[0]
            np.testing.assert_allclose(gp_mean(model,x[:9]),expected,atol=1e-12,rtol=0)


if __name__=='__main__':unittest.main()
