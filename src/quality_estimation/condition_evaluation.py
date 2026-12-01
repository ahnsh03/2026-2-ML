"""Equal weather/hour/site perception evaluation, with explicit support gaps.

The primary IoU is still one whole-image lane IoU. ROI counts are offline
FP/FN diagnostics. Repeated frames never increase a condition's macro weight.
"""
from collections import defaultdict
import numpy as np


def _mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def condition_metrics(records, *, hours, weathers=range(6), sites=None, minimum_GT_pixels=50):
    if not records or len({r['sample_id'] for r in records}) != len(records):
        raise ValueError('nonempty unique evaluation records required')
    hours, weathers = sorted(set(hours)), sorted(set(weathers))
    sites = sorted(set(sites if sites is not None else [r['site'] for r in records]))
    if (not hours or not weathers or not sites or minimum_GT_pixels < 1
            or any(r['hour'] not in hours or r['weather'] not in weathers or r['site'] not in sites for r in records)):
        raise ValueError('evaluation records must match the declared factorial grid')
    cells = defaultdict(list)
    errors = defaultdict(list)
    empty = []
    for r in records:
        counts = np.asarray(r['counts']['lane'], np.int64)
        if counts.shape != (3,) or (counts < 0).any():
            raise ValueError('nonnegative whole-image TP/FP/FN required')
        tp, fp, fn = counts
        key = (int(r['weather']), int(r['hour']), r['site'])
        cells[key]  # Register unsupported cells as well.
        if tp+fn >= minimum_GT_pixels:
            cells[key].append(float(tp/(tp+fp+fn)))
        else:
            empty.append(bool(tp+fp >= minimum_GT_pixels))
        if r.get('region_counts') is not None:
            regions = np.asarray(r['region_counts'], np.int64)
            if regions.shape != (9, 3) or not np.array_equal(regions.sum(0), counts):
                raise ValueError('offline ROI and whole-image counts differ')
            ntp, nfp, nfn = regions[[6, 7]].sum(0)
            missed = ntp+nfn >= 50 and ntp/(ntp+nfn) < .8
            false = ntp+nfp >= 50 and ntp/(ntp+nfp) < .8
            errors[key].append(bool(missed or false))
    planned = [(w, h, s) for w in weathers for h in hours for s in sites]
    missing = [f'{w}:{h}:{s}' for w, h, s in planned if not cells[(w,h,s)]]
    by_cell = {f'{w}:{h}': _mean(_mean(cells[(w,h,s)]) for s in sites if cells[(w,h,s)])
               for w in weathers for h in hours}
    supported_cells = [v for v in by_cell.values() if v is not None]
    by_weather = {str(w): _mean(by_cell[f'{w}:{h}'] for h in hours if by_cell[f'{w}:{h}'] is not None)
                  for w in weathers}
    by_hour = {str(h): _mean(by_cell[f'{w}:{h}'] for w in weathers if by_cell[f'{w}:{h}'] is not None)
               for h in hours}
    by_site = {s: _mean(_mean(cells[(w,h,s)]) for w in weathers for h in hours if cells[(w,h,s)])
               for s in sites}
    near_cell = [_mean(_mean(errors[(w,h,s)]) for s in sites if errors[(w,h,s)])
                 for w in weathers for h in hours]
    near_cell = [v for v in near_cell if v is not None]
    pooled_counts = np.asarray([r['counts']['lane'] for r in records], np.int64).sum(0)
    return dict(version='weather-hour-site-macro-1', rows=len(records),
        primary_condition_macro_IoU=_mean(supported_cells),
        all_planned_site_cells_supported=not missing, missing_site_cells=missing,
        planned_weather_hour_cells=len(weathers)*len(hours),
        supported_weather_hour_cells=len(supported_cells), planned_sites=sites,
        minimum_GT_pixels=minimum_GT_pixels, by_weather_hour=by_cell,
        by_weather=by_weather, by_hour=by_hour, by_site=by_site,
        supported_frame_counts={f'{w}:{h}:{s}': len(cells[(w,h,s)]) for w,h,s in planned},
        worst_condition_IoU=min(supported_cells) if supported_cells else None,
        bottom_decile_condition_mean=_mean(sorted(supported_cells)[:max(1,len(supported_cells)//10)]),
        pooled_pixel_IoU=float(pooled_counts[0]/pooled_counts.sum()) if pooled_counts.sum() else None,
        near_supported_error_condition_macro=_mean(near_cell),
        unsupported_global_GT_rows=len(empty),
        unsupported_global_GT_prediction_rate=_mean(empty),
        scope='Equal weather/hour cells, with equal supported-site means inside each cell. '
              'Frame-pooled IoU is secondary; unsupported cells are explicit and cannot pass full-grid gates. '
              'Near errors use fixed raw-GT ROI support, not a human visibility label.')


def paired_difference(before, after, *, hours, weathers=range(6), bootstrap=2000, seed=201202):
    left, right = ({r['sample_id']: r for r in rows} for rows in [before, after])
    if set(left) != set(right) or len(left) != len(before) or len(right) != len(after):
        raise ValueError('paired evaluation membership differs')
    for sid, a in left.items():
        b = right[sid]
        if any(a.get(k) != b.get(k) for k in ['pixel_sha256','weather','hour','site']):
            raise ValueError('paired source pixels or condition metadata differ')
        for head in a['counts']:
            ac, bc = a['counts'][head], b['counts'][head]
            if ac[0]+ac[2] != bc[0]+bc[2]:
                raise ValueError('paired ground-truth support changed')
    a = condition_metrics(before, hours=hours, weathers=weathers)
    b = condition_metrics(after, hours=hours, weathers=weathers, sites=a['planned_sites'])
    if a['missing_site_cells'] != b['missing_site_cells']:
        raise ValueError('paired GT-defined support population differs')
    keys = [k for k,v in a['by_weather_hour'].items() if v is not None]
    if not keys:
        raise ValueError('paired comparison has no GT-supported condition')
    delta = np.array([b['by_weather_hour'][k]-a['by_weather_hour'][k] for k in keys])
    rng = np.random.default_rng(seed)
    # Preserve each declared weather's equal weight when resampling hour blocks.
    indices = [np.array([i for i,k in enumerate(keys) if int(k.split(':')[0]) == w]) for w in weathers]
    indices = [i for i in indices if len(i)]
    values = []
    for _ in range(bootstrap):
        values.append(np.mean([delta[rng.choice(i,len(i),replace=True)].mean() for i in indices]))
    return dict(condition_macro_delta=_mean(delta),
        fixed_site_weather_stratified_hour_bootstrap95=np.quantile(values,[.025,.975]).tolist(),
        by_weather_delta={k:b['by_weather'][k]-v for k,v in a['by_weather'].items() if v is not None},
        by_hour_delta={k:b['by_hour'][k]-v for k,v in a['by_hour'].items() if v is not None},
        by_site_delta={k:b['by_site'][k]-v for k,v in a['by_site'].items() if v is not None},
        minimum_condition_delta=float(delta.min()),
        bootstrap_draws=bootstrap, seed=seed,
        scope='Paired weather-stratified hour-block diagnostic on fixed sites. '
              'Not a confidence interval over independent cities, training seeds or human safety outcomes.')
