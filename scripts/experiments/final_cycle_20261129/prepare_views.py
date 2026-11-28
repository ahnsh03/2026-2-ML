"""Freeze the declared 28/52/74 controls and fitting-constant pruning only.

This operation reads feature arrays from the quality-fitting pack. Neither Dev
outcomes nor GT arrays determine which columns enter the compact candidate.
"""
from pathlib import Path
import argparse,json
import numpy as np
from common.bridge import sha256_file
from quality_estimation.region_feature_views import feature_matrix


def make_views(data,schema,controls):
    expected={'base28':28,'env52':52,'review_support':74}
    if set(controls)!=set(expected):raise ValueError('three declared controls are required')
    for name,width in expected.items():
        if len(controls[name])!=width or len(set(controls[name]))!=width:
            raise ValueError('control feature count or uniqueness differs')
    result={name:dict(columns=columns,tasks=['quality']if name=='base28'else['quality','errors'])
            for name,columns in controls.items()}
    removed={}
    for name,tasks in [('env52',['quality']),('review_support',['errors'])]:
        columns=controls[name];x=feature_matrix(data,schema,columns)
        if not np.isfinite(x).all():raise ValueError('nonfinite fitting features')
        keep=np.ptp(x.astype(np.float64),axis=0)>0
        if not keep.any():raise ValueError('constant-only candidate')
        removed[name]=np.asarray(columns)[~keep].tolist()
        if not keep.all():result[name+'_compact']=dict(columns=np.asarray(columns)[keep].tolist(),tasks=tasks)
    return result,removed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['fit-pack','schema','controls','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve an existing view definition')
    with np.load(a.fit_pack)as z:
        data={k:z[k]for k in ['rgb','output','relations','uncertainty','morphology']}
    views,removed=make_views(data,json.loads(a.schema.read_text()),json.loads(a.controls.read_text()))
    a.output.write_text(json.dumps(views,indent=2)+'\n')
    a.output.with_suffix('.receipt.json').write_text(json.dumps(dict(
        fit_pack_sha256=sha256_file(a.fit_pack),schema_sha256=sha256_file(a.schema),
        controls_sha256=sha256_file(a.controls),views_sha256=sha256_file(a.output),
        removed_fitting_constants=removed,GT_used=False,Dev_used=False,
        compact_is_a_refit_candidate=True,source_sha256=sha256_file(Path(__file__))),indent=2)+'\n')
    print(json.dumps(dict(widths={k:len(v['columns'])for k,v in views.items()},removed=removed)),flush=True)


if __name__=='__main__':main()
