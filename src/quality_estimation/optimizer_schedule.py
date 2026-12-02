"""Separate an executed prefix from its predeclared cosine schedule horizon."""


def schedule_progress(step, executed_steps, horizon_steps=None):
    horizon = executed_steps if horizon_steps is None else horizon_steps
    if (type(step) is not int or type(executed_steps) is not int or type(horizon) is not int
            or not 1 <= step <= executed_steps <= horizon):
        raise ValueError('integer step <= executed steps <= schedule horizon required')
    return (step - 1) / max(horizon - 1, 1)
