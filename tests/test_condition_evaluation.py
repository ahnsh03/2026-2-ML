import copy
import pytest
from quality_estimation.condition_evaluation import condition_metrics, paired_difference


def row(sid, hour, counts):
    return dict(sample_id=sid, pixel_sha256=sid, site='site', weather=0, hour=hour,
                counts={'lane':counts})


def test_repeated_easy_frames_do_not_dominate_condition_macro():
    records = [row('easy'+str(i),13,[90,0,10]) for i in range(100)]
    records.append(row('hard',1,[10,0,90]))
    score = condition_metrics(records,hours=[1,13],weathers=[0])
    assert score['primary_condition_macro_IoU'] == pytest.approx(.5)
    assert score['pooled_pixel_IoU'] > .89
    assert score['all_planned_site_cells_supported']


def test_missing_conditions_are_explicit_and_cannot_pass_full_grid():
    score = condition_metrics([row('a',13,[90,0,10])],hours=[1,13],weathers=[0])
    assert not score['all_planned_site_cells_supported']
    assert score['missing_site_cells'] == ['0:1:site']
    assert score['by_weather_hour']['0:1'] is None


def test_pairing_rejects_changed_gt_even_if_ids_are_the_same():
    before = [row('a',13,[90,0,10])]
    after = [row('a',13,[91,0,10])]
    with pytest.raises(ValueError,match='ground-truth support'):
        paired_difference(before,after,hours=[13],weathers=[0],bootstrap=10)


def test_pairing_uses_condition_blocks_and_preserves_membership():
    before = [row('a',1,[50,0,50]),row('b',13,[80,0,20])]
    after = copy.deepcopy(before)
    after[0]['counts']['lane']=[70,0,30]
    after[1]['counts']['lane']=[90,0,10]
    result = paired_difference(before,after,hours=[1,13],weathers=[0],bootstrap=100)
    assert result['condition_macro_delta'] == pytest.approx(.15)
    assert result['fixed_site_weather_stratified_hour_bootstrap95'][0] > 0


def test_roi_accounting_must_match_whole_image():
    record=row('a',13,[90,0,10]);record['region_counts']=[[0,0,0]]*9
    with pytest.raises(ValueError,match='ROI and whole-image'):
        condition_metrics([record],hours=[13],weathers=[0])


def test_pairing_does_not_invent_a_score_without_GT_support():
    record=row('a',13,[0,100,0])
    with pytest.raises(ValueError,match='no GT-supported condition'):
        paired_difference([record],[record],hours=[13],weathers=[0])
