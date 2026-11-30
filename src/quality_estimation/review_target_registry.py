"""Named offline review targets; missing visibility support is never normal."""
import numpy as np
from .tolerant_review import tolerant_targets,tolerant_review_definition
from . import coherent_visibility


def target_definition(recipe='stats_r1',mode='binary_events'):
    if recipe=='stats_r1':return tolerant_review_definition(1,mode)
    for band in [16,32]:
        if recipe=='coherent_contrast02_band'+str(band)+'_r1':
            return coherent_visibility.definition(band,mode)
    raise ValueError('unknown primary review target recipe')


def targets_for_pack(pack,recipe='stats_r1'):
    target_definition(recipe)
    if recipe=='stats_r1':return tolerant_targets(pack['stats_r1'])
    return coherent_visibility.targets(pack['stats_'+recipe],pack['stats_r1'])


def normal_mask(target):
    errors=target['error_targets'][:,[0,2]].astype(bool).any(1)
    known=np.asarray(target.get('normal_eligible',np.ones(len(errors),bool)),bool)
    if known.shape!=errors.shape:raise ValueError('normal eligibility differs')
    return ~errors&known


def validate_definition(definition):
    """Return a canonical supported definition; reject self-consistent inventions."""
    if not isinstance(definition,dict):raise ValueError('explicit target definition required')
    version=definition.get('version')
    if version=='coherent-visibility-review-target-1':
        expected=coherent_visibility.definition(definition['row_band_pixels'],definition['target_mode'])
    elif version=='tolerance-aware-review-target-definition-1':
        expected=tolerant_review_definition(definition['radius'],definition['target_mode'])
    else:
        from .visibility_targets import visibility_review_definition
        expected=visibility_review_definition(definition['proxy_name'],definition['target_mode'])
    if definition!=expected:raise ValueError('review target definition differs from its canonical recipe')
    return expected
