"""Prospectively declared equal-condition neural adoption and matched contrasts."""

from .condition_evaluation import paired_difference


def judge(parent, child, old, new, gates):
    """Require full condition support, bounded subgroup losses and retention."""
    p = gates['perception_gates']
    r = gates['legacy_retention']
    failures = []
    if not parent['all_planned_site_cells_supported'] or not child['all_planned_site_cells_supported']:
        failures.append('full_condition_support')
    gain = child['primary_condition_macro_IoU'] - parent['primary_condition_macro_IoU']
    if gain < p['minimum_macro_IoU_gain']:
        failures.append('minimum_macro_gain')
    deltas = {}
    for group, limit in [('site', 'maximum_site_IoU_drop'),
                         ('weather', 'maximum_weather_macro_drop'),
                         ('hour', 'maximum_hour_macro_drop'),
                         ('weather_hour', 'maximum_cell_IoU_drop')]:
        left, right = parent['by_' + group], child['by_' + group]
        if set(left) != set(right):
            raise ValueError('condition membership changed: ' + group)
        delta = {k: right[k] - v for k, v in left.items() if v is not None and right[k] is not None}
        deltas[group] = delta
        if not delta or min(delta.values()) < -p[limit]:
            failures.append('maximum_' + group + '_drop')
    if sum(v > 0 for v in deltas['site'].values()) < p['minimum_improved_sites']:
        failures.append('minimum_improved_sites')
    if child['bottom_decile_condition_mean'] < parent['bottom_decile_condition_mean'] - p['maximum_bottom_decile_drop']:
        failures.append('bottom_decile_drop')
    before, after = parent['near_supported_error_condition_macro'], child['near_supported_error_condition_macro']
    if before is not None and (after is None or after > before + p['maximum_near_error_macro_increase']):
        failures.append('near_error_increase')
    for head in ['lane', 'drivable', 'white', 'yellow', 'stopline']:
        before, after = old['pooled_pixel_iou'][head], new['pooled_pixel_iou'][head]
        limit = r[head + '_pooled_drop'] if head in ['lane', 'drivable'] else r['marking_class_pooled_drop']
        if before is not None and (after is None or after < before - limit):
            failures.append('retention_' + head)
    if set(old['by_view']) != set(new['by_view']):
        raise ValueError('retention view membership changed')
    for view, heads in old['by_view'].items():
        for head, before in heads.items():
            after = new['by_view'][view][head]
            if before is not None and (after is None or after < before - r['view_lane_drivable_drop']):
                failures.append('retention_' + view + '_' + head)
    before, after = old['near_supported_error_rate'], new['near_supported_error_rate']
    if before is not None and (after is None or after > before + r['front_near_error_increase']):
        failures.append('retention_near_error')
    return dict(passes=not failures, failed_gates=failures, macro_gain=gain, subgroup_deltas=deltas)


def common_checkpoint(records, arms, steps=(10000, 20000, 30000)):
    """One step budget shared by every arm; no arm-specific early stopping."""
    keys = [(r['arm'], r['step']) for r in records]
    expected = {(a, s) for a in arms for s in steps}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError('complete unique matched arm/step grid required')
    means = {s: sum(r['condition']['primary_condition_macro_IoU'] for r in records if r['step'] == s) / len(arms)
             for s in steps}
    best = max(means.values())
    return min(s for s in steps if means[s] >= best - .0005), means


def choose(records, step):
    order = ['ReplayOnlyCumulative', 'UniformRandom', 'RGBBalancedRandom', 'LegacyGP',
             'CommonIoU', 'ClusterIoU', 'RGBBalancedRisk']
    eligible = [r for r in records if r['step'] == step and r['decision']['passes']]
    if not eligible:
        return None
    best = max(r['condition']['primary_condition_macro_IoU'] for r in eligible)
    return min((r for r in eligible if r['condition']['primary_condition_macro_IoU'] >= best - .001),
               key=lambda r: order.index(r['arm']))


def contrast(before, after, gates, *, hours):
    result = paired_difference(before, after, hours=hours)
    result['minimum_effect_and_interval_pass'] = (
        result['condition_macro_delta'] >= gates['method_effect_minimum'] and
        result['fixed_site_weather_stratified_hour_bootstrap95'][0] > gates['method_effect_interval_lower_minimum'])
    return result
