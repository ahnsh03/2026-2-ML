import unittest
import numpy as np
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor
from quality_estimation.compact_inputs import compact_gp,compact_forest,forest_used_columns
from quality_estimation.portable_forest import PortableForest
from quality_estimation.spatial_gp import SpatialQualityGP


class CompactInputTests(unittest.TestCase):
    def test_gp_mean_and_both_covariances_survive_projection_including_new_constant_column_values(self):
        rng=np.random.default_rng(7);x=rng.random((40,3));x[:,2]=0;y=np.c_[x[:,0],x[:,1]]
        for kernel in ['isotropic','additive']:
            model=SpatialQualityGP(kernel_mode=kernel,feature_groups=['rgb','output','output']).fit(x,y)
            model.feature_names_=np.array(['a','b','constant']);small,keep=compact_gp(model)
            test=rng.random((7,3));before=model.predict(test);after=small.predict(test[:,keep])
            for a,b in zip(before,after):np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(model.posterior_covariance(test),small.posterior_covariance(test[:,keep]))
            self.assertEqual(model.n_features_in_,3);self.assertEqual(small.n_features_in_,2)

    def test_forest_probabilities_and_regression_remain_exact_without_unused_inputs(self):
        rng=np.random.default_rng(8);x=rng.random((80,3));x[:,2]=0
        for estimator,y in [(RandomForestRegressor(n_estimators=5,random_state=2),x[:,0]),
                            (RandomForestClassifier(n_estimators=5,random_state=2),x[:,0]>.5)]:
            original=PortableForest.from_sklearn(estimator.fit(x,y),['a','b','constant'])
            keep=forest_used_columns([original]);small=compact_forest(original,keep);test=rng.random((9,3))
            predict='predict_proba'if original.kind=='classification'else'predict'
            np.testing.assert_array_equal(getattr(original,predict)(test),getattr(small,predict)(test[:,keep]))
            self.assertEqual(original.n_features_in_,3);self.assertNotIn(2,keep)
            with self.assertRaises(ValueError):compact_forest(original,[])


if __name__=='__main__':unittest.main()
