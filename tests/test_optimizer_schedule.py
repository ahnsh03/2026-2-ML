import numpy as np
import pytest
from quality_estimation.optimizer_schedule import schedule_progress


def test_prefix_preserves_every_original_learning_rate_value():
    executed, horizon = 10000, 30000
    before, after = [], []
    for step in range(1, executed + 1):
        previous = (step - 1) / max(horizon - 1, 1)
        current = schedule_progress(step, executed, horizon)
        before.append(.2 + .8 * .5 * (1 + np.cos(np.pi * previous)))
        after.append(.2 + .8 * .5 * (1 + np.cos(np.pi * current)))
    assert np.array_equal(before, after)
    assert schedule_progress(executed, executed, horizon) < 1


def test_default_keeps_historical_full_execution_schedule():
    for count in [1, 20, 10000]:
        for step in [1, count]:
            assert schedule_progress(step, count) == (step - 1) / max(count - 1, 1)


@pytest.mark.parametrize('values', [(0, 2, 3), (3, 2, 3), (1, 10, 9), (True, 3, 3), (1, 3, 3.0)])
def test_invalid_prefix_is_not_silently_accepted(values):
    with pytest.raises(ValueError):
        schedule_progress(*values)
