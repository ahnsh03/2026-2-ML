"""Compare candidate feature vectors and the fast Semantic reader with the full published ROI recipe."""
import time
from quality_estimation.road_structure_features import extract_road_structure
from quality_estimation.spatial_features import extract_global_uncertainty
from quality_estimation.region_candidates import extract_candidates
from quality_estimation.native import JpegNativeSamples
from extract import *
def check(k):
    dest=ROOT/k/'features/00000.npz'
    while not dest.exists():time.sleep(20)
    rows_=protected_rows(k)[:8];schema=json.loads((PILOT/'features/schema.json').read_text())
    native=JpegNativeSamples(Path('/'),rows_,90)
    model=load_target_model(F0,'cuda',weights='ema');model.model.eval();inputs=[native[i] for i in range(8)]
    tensors=torch.from_numpy(np.stack([v['image'] for v in inputs])).cuda()
    with torch.inference_mode():
        d,p=model.model(tensors);d=d.argmax(1).cpu().numpy();p=p.float().softmax(1).cpu().numpy()
    delta_x=delta_env=0.
    with np.load(dest) as bank:
        for i,item in enumerate(inputs):
            f=read_native(rows_[i])
            np.testing.assert_array_equal(item['image'],f[0]);np.testing.assert_array_equal(item['rgb'],f[2])
            np.testing.assert_array_equal(np.isin(item['target'][12:372],[1,2]),f[3])
            packed=extract_candidates(item['rgb'],reduce_heads(d[i],p[i],item['geometry']),PROFILE,include_histograms=False)
            packed['uncertainty']=extract_global_uncertainty(p[i,:,12:372]);packed['morphology']=extract_road_structure(p[i,:,12:372],PROFILE)
            packed={key:value[None] for key,value in packed.items()}
            xx=feature_matrix(packed,schema,COL)[0];ee=feature_matrix(packed,schema,ENV)[0]
            delta_x=max(delta_x,float(np.abs(xx-bank['x'][i]).max()));delta_env=max(delta_env,float(np.abs(ee-bank['env'][i]).max()))
            np.testing.assert_allclose(xx,bank['x'][i],rtol=1e-6,atol=1e-6);np.testing.assert_allclose(ee,bank['env'][i],rtol=1e-6,atol=1e-6)
    save(ROOT/k/'native_feature_parity.json',dict(rows=len(inputs),ids=[r['sample_id'] for r in rows_],quality_columns=28,environment_raw_columns=len(ENV),max_abs_feature_difference=delta_x,max_abs_environment_difference=delta_env,native_target_all_pixels_exact=True))
if __name__=='__main__':
    deterministic()
    for k in ('round1','round2','round3'):check(k)
