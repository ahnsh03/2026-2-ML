"""A neural release cannot relabel its parent or bypass a confirmation guard."""
from copy import deepcopy
import json

import pytest

from common.bridge import sha256_file
from quality_estimation.downstream_adoption import judge
from scripts.experiments.downstream_validation_20261202.publish_perception_release import (
    confirmed_candidate, parent_version)


def test_parent_is_resolved_from_exact_executed_lineage():
    registry = {'releases': {
        'r2': {'checkpoint_sha256': 'older', 'adaptation_run_sha256': 'old-run'},
        'r3': {'checkpoint_sha256': 'parent', 'adaptation_run_sha256': 'parent-run'}}}
    identity = dict(checkpoint_sha256='parent', adaptation_run_sha256='parent-run')
    assert parent_version(registry, identity) == 'r3'
    registry['releases']['duplicate'] = deepcopy(registry['releases']['r3'])
    with pytest.raises(ValueError, match='exactly one'):
        parent_version(registry, identity)


def sealed_fixture(tmp_path, *, reported_hour_loss=False):
    base = dict(all_planned_site_cells_supported=True, primary_condition_macro_IoU=.7,
        by_site={'a': .7, 'b': .7}, by_weather={'0': .7}, by_hour={'1': .6, '13': .8},
        by_weather_hour={'0:1': .6, '0:13': .8}, bottom_decile_condition_mean=.6,
        near_supported_error_condition_macro=.2)
    child = deepcopy(base)
    child.update(primary_condition_macro_IoU=.72, by_site={'a': .72, 'b': .72},
        by_hour={'1': .62, '13': .82}, by_weather_hour={'0:1': .62, '0:13': .82})
    old = dict(pooled_pixel_iou={h: .8 for h in ['lane', 'drivable', 'white', 'yellow', 'stopline']},
        by_view={'front': {'lane': .8, 'drivable': .8}}, near_supported_error_rate=.2)
    gates = dict(perception_gates=dict(minimum_macro_IoU_gain=.003, minimum_improved_sites=2,
        maximum_site_IoU_drop=.03, maximum_weather_macro_drop=.01,
        maximum_hour_macro_drop=.02, maximum_cell_IoU_drop=.05,
        maximum_bottom_decile_drop=.01, maximum_near_error_macro_increase=.01),
        legacy_retention=dict(lane_pooled_drop=.005, drivable_pooled_drop=.003,
        marking_class_pooled_drop=.01, view_lane_drivable_drop=.01, front_near_error_increase=.01))
    identity = dict(checkpoint_sha256='child', adaptation_run_sha256='run')
    selected = dict(arm='UniformRandom', step=10000, condition=child, legacy_retention=old,
        perception_identity=identity, decision=judge(base, child, old, old, gates))
    protocol = tmp_path / 'protocol'
    reports = tmp_path / 'reports'
    protocol.mkdir(); reports.mkdir()
    def write(path, value):
        path.write_text(json.dumps(value))
    gp = protocol / 'downstream_gates_v1.json'
    cp = protocol / 'perception_Dev_choice_v1.json'
    op = protocol / 'confirmation_outcome_opening_v1.json'
    write(gp, gates)
    write(cp, dict(selected=selected, common_step=10000, gates_sha256=sha256_file(gp),
        parent=dict(condition=base, legacy_retention=old)))
    write(op, dict(choice_sha256=sha256_file(cp), selected_identity=identity))
    fresh = deepcopy(selected)
    if reported_hour_loss:
        # The reported pass stays true while an actual hour violates its guard.
        fresh['condition']['by_hour']['1'] = .5
    report = dict(choice_sha256=sha256_file(cp), outcome_opening_sha256=sha256_file(op),
        confirmation_did_not_reselect=True, selected_NN_passes_confirmation=True,
        Dev_selected_arm='UniformRandom', common_step=10000,
        selected_perception_identity=identity, parent_condition=base, candidates=[fresh])
    write(reports / 'perception_confirmation_v1.json', report)
    return report


def test_sealed_passing_candidate_is_eligible(tmp_path):
    sealed_fixture(tmp_path)
    assert confirmed_candidate(tmp_path)[0]['arm'] == 'UniformRandom'


def test_reported_pass_cannot_hide_a_failed_hour_guard(tmp_path):
    sealed_fixture(tmp_path, reported_hour_loss=True)
    with pytest.raises(ValueError, match='guards do not recompute'):
        confirmed_candidate(tmp_path)


def test_changed_dev_choice_invalidates_confirmation(tmp_path):
    sealed_fixture(tmp_path)
    path = tmp_path / 'protocol/perception_Dev_choice_v1.json'
    value = json.loads(path.read_text())
    value['selected']['arm'] = 'ClusterIoU'
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='sealed development'):
        confirmed_candidate(tmp_path)
