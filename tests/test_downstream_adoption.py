from copy import deepcopy
import pytest
from quality_estimation.downstream_adoption import common_checkpoint, choose, judge


def test_shared_budget_rejects_incomplete_and_prefers_earlier_tie():
    rows = [dict(arm=a, step=s, condition=dict(primary_condition_macro_IoU=.7 + (s == 30000) * .0003))
            for a in ['a','b'] for s in [10000,20000,30000]]
    assert common_checkpoint(rows, ['a','b'])[0] == 10000
    with pytest.raises(ValueError, match='complete unique'):
        common_checkpoint(rows[:-1], ['a','b'])
    rows.append(rows[-1])
    with pytest.raises(ValueError, match='complete unique'):
        common_checkpoint(rows, ['a','b'])


def test_choice_requires_gates_and_uses_declared_complexity_tie():
    rows = [dict(arm=a,step=10000,condition=dict(primary_condition_macro_IoU=v),decision=dict(passes=p))
            for a,v,p in [('ReplayOnlyCumulative',.704,True),('ClusterIoU',.7048,True),('LegacyGP',.8,False)]]
    assert choose(rows,10000)['arm'] == 'ReplayOnlyCumulative'
    assert choose(rows,20000) is None


def test_good_average_cannot_hide_hour_loss_or_missing_support():
    base = dict(all_planned_site_cells_supported=True, primary_condition_macro_IoU=.7,
                by_site={'a':.7,'b':.7},by_weather={'0':.7},by_hour={'1':.6,'13':.8},
                by_weather_hour={'0:1':.6,'0:13':.8},bottom_decile_condition_mean=.6,
                near_supported_error_condition_macro=.2)
    child = deepcopy(base)
    child.update(primary_condition_macro_IoU=.72, by_site={'a':.72,'b':.72},
                 by_hour={'1':.57,'13':.87},by_weather_hour={'0:1':.57,'0:13':.87})
    retention = dict(pooled_pixel_iou={h:.8 for h in ['lane','drivable','white','yellow','stopline']},
                     by_view={'front':{'lane':.8,'drivable':.8}},near_supported_error_rate=.2)
    gates=dict(perception_gates=dict(minimum_macro_IoU_gain=.003,minimum_improved_sites=2,
        maximum_site_IoU_drop=.03,maximum_weather_macro_drop=.01,maximum_hour_macro_drop=.02,
        maximum_cell_IoU_drop=.05,maximum_bottom_decile_drop=.01,maximum_near_error_macro_increase=.01),
        legacy_retention=dict(lane_pooled_drop=.005,drivable_pooled_drop=.003,
        marking_class_pooled_drop=.01,view_lane_drivable_drop=.01,front_near_error_increase=.01))
    decision=judge(base,child,retention,retention,gates)
    assert decision['failed_gates']==['maximum_hour_drop']
    child['all_planned_site_cells_supported']=False
    assert 'full_condition_support' in judge(base,child,retention,retention,gates)['failed_gates']
