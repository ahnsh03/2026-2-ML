"""Primary subsampling and complete temporal replay share immutable raw lineage."""
import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from common.bridge import sha256_file


def test_all_accepted_replay_preserves_the_primary_subset_and_every_raw_frame(tmp_path):
    source=Path(__file__).resolve().parents[1]/'scripts/experiments/visibility_cycle_20261130/register_capture_roles.py'
    spec=importlib.util.spec_from_file_location('visibility_capture_registration_test',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    collection=tmp_path/'collection';run=collection/'runs'/'trial';run.mkdir(parents=True)
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(routes=[dict(
        route_id='road',role='quality_fit',expected_support_stratum='geometry-only')]))+'\n')
    records=[]
    for i in range(6):
        files={};seen={}
        for name in ['Intensity','Semantic','Depth','Instance']:
            path=collection/(str(i)+'_'+name+'.png')
            pixels=np.full((720,1280,3),i,np.uint8)
            assert cv2.imwrite(str(path),pixels)
            files[name]=dict(path=path.name,sha256=sha256_file(path))
            seen[name]=dict(state=dict(state=dict(transform=dict(location=dict(x=i,y=0)))))
        records.append(dict(accepted=True,sample_id='sample'+str(i),files=files,first_seen=seen,
                            requested_utc='2026-11-30T01:00:00+00:00'))
    (run/'manifest.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in records))
    (run/'summary.json').write_text(json.dumps(dict(role='quality_fit',route_id='road',run_id='trial',
        weather=0,hour=13,plan_sha256=sha256_file(plan))))
    (run/'_SUCCESS').write_text('complete\n')
    base=['register','--collection',str(collection),'--data-root',str(tmp_path),
          '--plans',str(plan),'--roles','quality_fit']
    for name,extra in [('primary',[]),('replay',['--all-accepted'])]:
        with patch.object(sys,'argv',base+['--output',str(tmp_path/name)]+extra):module.main()
    primary=json.loads((tmp_path/'primary/index.json').read_text())['quality_fit']['rows']
    replay=json.loads((tmp_path/'replay/index.json').read_text())['quality_fit']['rows']
    assert len(primary)==5 and len(replay)==6
    by_id={r['sample_id']:r for r in replay}
    assert all(by_id[r['sample_id']]==r for r in primary)
    assert (tmp_path/'primary/raw_front_manifest.jsonl').read_text().count('\n')==6
    receipt=json.loads((tmp_path/'replay/receipt.json').read_text())
    assert receipt['primary_uniform_assessment']is False and receipt['frames_per_condition']is None
    assert receipt['runs'][0]['selected']==6 and receipt['original_RGB_copies']==0
