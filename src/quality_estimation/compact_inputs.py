"""Lossless inference-contract projection after fitting/selection.

This is not statistical feature selection or retraining. GP fitting constants
and columns never referenced by forest splits cannot affect these fitted models.
The original training feature list/width must remain in the export provenance.
"""
import copy
import numpy as np
from .portable_forest import PortableForest


def compact_gp(model):
    keep=np.asarray(model.selected_,int)
    if keep.ndim!=1 or not len(keep) or len(set(keep.tolist()))!=len(keep):
        raise ValueError('invalid fitted GP input projection')
    compact=copy.copy(model)
    compact.n_features_in_=len(keep)
    compact.selected_=np.arange(len(keep),dtype=np.int64)
    if hasattr(model,'feature_names_'):compact.feature_names_=np.asarray(model.feature_names_)[keep].copy()
    if model.feature_groups is not None:compact.feature_groups=np.asarray(model.feature_groups)[keep].tolist()
    return compact,keep


def forest_used_columns(models):
    if not models:raise ValueError('forest group required')
    columns=models[0].feature_names
    if any(m.feature_names!=columns for m in models):raise ValueError('forest group input order differs')
    used=np.unique(np.concatenate([m.features[m.left>=0]for m in models]))
    # The portable schema requires one input even for an all-constant forest.
    return used.astype(int)if len(used)else np.array([0],int)


def compact_forest(model,keep):
    keep=np.asarray(keep,int)
    if(keep.ndim!=1 or not len(keep)or len(set(keep.tolist()))!=len(keep)
            or(keep<0).any()or(keep>=model.n_features_in_).any()):raise ValueError('invalid forest projection')
    mapping=np.full(model.n_features_in_,-1,int);mapping[keep]=np.arange(len(keep))
    nonleaf=model.left>=0
    if(mapping[model.features[nonleaf]]<0).any():raise ValueError('cannot remove a referenced forest input')
    features=model.features.copy();features[nonleaf]=mapping[features[nonleaf]]
    metadata=copy.deepcopy(model.metadata)
    metadata['source_training_feature_count']=metadata.get('source_training_feature_count',model.n_features_in_)
    metadata['source_training_ordered_features']=metadata.get('source_training_ordered_features',model.feature_names)
    metadata['n_features']=len(keep);metadata['ordered_features']=[model.feature_names[i]for i in keep]
    metadata['projection']='Only unused split inputs removed; fitted tree values/thresholds unchanged.'
    return PortableForest(metadata,model.offsets,model.left,model.right,features,model.thresholds,model.values,model.classes_)
