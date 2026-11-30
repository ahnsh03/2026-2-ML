import json
from pathlib import Path
import numpy as np
import pytest
from common.bridge import sha256_file
from quality_estimation.confirmation_geography import point_to_polylines,validate


def fixture(tmp):
    entries=[]
    for name,points in [('fit',[[100,100]]),('cal',[[200,200]]),('opened_Dev',[[0,0]])]:
        path=tmp/(name+'.npz');np.savez_compressed(path,xy=points)
        entries.append(dict(asset_id=name,path=str(path),sha256=sha256_file(path)))
    plan=tmp/'prior.json';plan.write_text(json.dumps(dict(routes=[dict(points=[[300,300],[310,300]])])))
    spec=dict(version='quality-location-geography-1',required_history_asset_ids=['fit','cal','opened_Dev'],
        historical_packs=entries,prior_plans=[dict(path=str(plan),sha256=sha256_file(plan))],
        planned_limits=dict(historical_XY_m=20,prior_route_m=42,between_new_routes_m=42),
        captured_limits=dict(historical_XY_m=18,prior_route_m=40,between_new_routes_m=40))
    path=tmp/'geography.json';path.write_text(json.dumps(spec));return path,spec


def test_distance_checks_segment_interiors_rather_than_only_waypoint_vertices():
    result=point_to_polylines([[50,1],[50,0]],[np.array([[0.,0.],[100.,0.]])])
    np.testing.assert_array_equal(result,[1,0])


def test_opened_development_role_is_checked_as_well_as_training_and_calibration(tmp_path):
    path,spec=fixture(tmp_path)
    result=validate([[0,1],[0,2]],['new','new'],path)
    assert not result['passed']and'new:historical_XY'in result['failed_checks']
    spec['historical_packs']=spec['historical_packs'][:-1];path.write_text(json.dumps(spec))
    with pytest.raises(ValueError,match='all declared historical'):validate([[0,1]],['new'],path)


def test_changed_geography_bytes_are_rejected_and_actual_guard_is_enforced(tmp_path):
    path,spec=fixture(tmp_path)
    result=validate([[40,40],[41,40]],['new','new'],path)
    assert result['passed']
    np.savez_compressed(Path(spec['historical_packs'][0]['path']),xy=[[40,40]])
    with pytest.raises(ValueError,match='historical geography pack changed'):validate([[40,40]],['new'],path)
