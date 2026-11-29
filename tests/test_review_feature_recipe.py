import json
from types import SimpleNamespace
import pytest
from quality_estimation.review_feature_recipe import resolve_review_features


def test_only_named_GT_free_candidate_arrays_can_enter_review(tmp_path):
    path=tmp_path/'recipe.json'
    spec=dict(version='review-feature-recipe-1',columns=['near.lane_fraction'],groups=['prediction'])
    path.write_text(json.dumps(spec))
    schema={'output':['near.lane_fraction']}
    assert resolve_review_features(None,schema,path)==(['near.lane_fraction'],['prediction'])
    for columns,groups in [(['whole_IoU'],['prediction']),
                           (['near.lane_fraction']*2,['prediction']*2),
                           (['near.lane_fraction'],[]),
                           (['near.lane_fraction'],['simulator_weather'])]:
        path.write_text(json.dumps(dict(spec,columns=columns,groups=groups)))
        with pytest.raises(ValueError):resolve_review_features(None,schema,path)


def test_default_preserves_reference_order_and_groups():
    reference=SimpleNamespace(error_columns=['b','a'],errors=SimpleNamespace(feature_groups=['rgb','prediction']))
    assert resolve_review_features(reference,{})==(['b','a'],['rgb','prediction'])
