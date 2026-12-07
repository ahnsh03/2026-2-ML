"""Generate lossless masks from the corrected Semantic manifest and validate the per-frame lineage."""
import sys
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from quality_estimation.adaptation_cache import prepare_one
from job import *

def main():
    cv2.setNumThreads(1)
    k,arm=sys.argv[1:]
    out=admit_path(k,arm)
    data={r['sample_id']:r for r in protected_rows(k)}
    ids=random_ids(k) if arm=='Random' else json.loads((ROOT/k/'selection'/(arm+'.json')).read_text())['ids']
    assert len(ids)==len(set(ids))==4096
    if out.is_file():
        existing=rows(out)
        assert [r['sample_id'] for r in existing]==sorted(ids) and all(r['expected_sha256']==data[r['sample_id']]['expected_sha256'] for r in existing)
        return
    ov={r['sample_id']:r for r in rows(Path('/corrected/full_release/overrides.jsonl'))}
    def bake(key):
        r=prepare_one(Path('/'),data[key],ROOT/'new-cache')
        assert r['pixel_sha256']==r['expected_pixel_sha256']
        rel='new-cache/'+r['cache_relative']
        r['archive_cache']={n:rel+'/'+n for n in ['input_rgb.png','targets.png','native_marking.png','receipt.json']}
        if key in ov:
            expected=Path('/corrected/full_release')/ov[key]['outputs']['road_marking']['path']
            mask=cv2.imread(str(expected),cv2.IMREAD_UNCHANGED)
            check=cv2.imread(str(ROOT/r['archive_cache']['native_marking.png']),cv2.IMREAD_UNCHANGED)
            assert mask is not None and np.array_equal(mask,check),key
        return r
    results=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for r in pool.map(bake,sorted(ids)):
            results.append(r)
            if len(results)%512==0:print(k,arm,'baked',len(results),flush=True)
    save_rows(out,results)
    save(out.with_suffix('.receipt.json'),dict(rows=len(results),manifest_sha256=sha(out),corrected_semantic_used=sum(key in ov for key in ids),round_input=sha(L/(k+'.jsonl')),native_mask_compared_to_review=True))
if __name__=='__main__':main()
