import json
from pathlib import Path
import numpy as np
import pytest
from common.bridge import sha256_file
from scripts.experiments.visibility_cycle_20261130.reclassify_feature_subset import transition


def test_role_transition_preserves_values_and_explicitly_binds_history(tmp_path):
    ids=np.array(['a','b']);pixels=np.array(['p','q']);counts=np.zeros((2,9,3),int)
    pack=tmp_path/'pack.npz';dense=tmp_path/'target.npz';hist=tmp_path/'RGB.npz'
    index=tmp_path/'index.json';schema=tmp_path/'schema.json';record=tmp_path/'decision.json'
    index.write_text(json.dumps({'development':{'rows':[
        dict(sample_id=sid,site=site,adaptation_role='development')for sid,site in zip(ids,['junction','road'])]}}))
    schema.write_text('{}');record.write_text('{"decision":"opened junction enters fitting; a new holdout stays separate"}')
    np.savez(pack,ids=ids,input_pixel_sha256=pixels,counts=counts,rgb=np.array([[1.],[2.]]))
    np.savez(dense,ids=ids,input_pixel_sha256=pixels,counts=counts,stats_r1=np.zeros((2,9,4),int))
    np.savez(hist,ids=ids,input_pixel_sha256=pixels,X=np.array([[3.],[4.]]),columns=np.array(['RGB']))
    identity={'fixed':'NN'}
    pack.with_suffix('.json').write_text(json.dumps(dict(sha256=sha256_file(pack),
        index_sha256=sha256_file(index),schema_sha256=sha256_file(schema),perception_identity=identity)))
    dense.with_suffix('.json').write_text(json.dumps(dict(sha256=sha256_file(dense),perception_identity=identity)))
    args=dict(pack=pack,dense=dense,environment=hist,index=index,schema=schema,
        source_role='development',current_role='quality_fit',sites=['junction'],exclude_sites=[],
        record=record,reason='Opened development is now training',output=tmp_path/'transition')
    result=transition(**args);assert result['rows_selected']==1
    row=json.loads((args['output']/'index.json').read_text())['quality_fit']['rows'][0]
    assert row['adaptation_role']=='quality_fit'and row['previous_adaptation_role']=='development'
    assert row['role_history'][0]['decision_record_sha256']==sha256_file(record)
    with np.load(args['output']/'features.npz')as z:np.testing.assert_array_equal(z['rgb'],[[1.]])
    with pytest.raises(ValueError):transition(**dict(args,output=tmp_path/'forbidden',source_role='confirmation'))
