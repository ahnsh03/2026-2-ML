"""Resolve explicit GT-free feature ablations without changing the quality model."""
import json
from pathlib import Path
from common.bridge import sha256_file


def review_implementation_snapshot():
    root=Path(__file__).parent
    return {name:sha256_file(root/name) for name in
            ['spatial_gp.py','review_feature_recipe.py','tolerant_review.py','lane_shape_features.py',
             'prediction_component_features.py','prediction_rgb_features.py']}


def resolve_review_features(reference, schema, recipe=None):
    if recipe is None:
        return list(reference.error_columns), list(reference.errors.feature_groups)
    spec = json.loads(Path(recipe).read_text())
    if spec.get('version') != 'review-feature-recipe-1':
        raise ValueError('unknown review feature recipe')
    columns, groups = spec['columns'], spec['groups']
    allowed = {name for kind in ['rgb', 'output', 'relations', 'histograms',
                                'uncertainty', 'morphology', 'shape', 'components', 'agreement']
               for name in schema.get(kind, [])}
    if (not columns or len(set(columns)) != len(columns)
            or not set(columns) <= allowed or len(groups) != len(columns)
            or any(g not in ['rgb', 'prediction', 'relation'] for g in groups)):
        raise ValueError('review recipe must name unique GT-free columns and aligned groups')
    return columns, groups
