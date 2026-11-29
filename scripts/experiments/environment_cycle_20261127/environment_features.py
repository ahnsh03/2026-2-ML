"""RGB-only weather/illumination histogram candidates on the frozen nine-region profile."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,time,hashlib
import cv2,numpy as np
from quality_estimation.region_candidates import candidate_schema,native_histograms,extract_candidates
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.image_io import read_image,decoded_pixel_sha256
from quality_estimation.rgb_encoding import input_transform,jpeg_roundtrip_rgb,validate_source_reencoding


def main():
    p=argparse.ArgumentParser();p.add_argument('--index',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--jpeg-quality',type=int);p.add_argument('--rgb-output',type=Path,help='Optional named RGB summaries, without inference or GT')
    a=p.parse_args();transform=input_transform(a.jpeg_quality)
    repo=Path(__file__).resolve().parents[3]
    components={name:hashlib.sha256((repo/'src/quality_estimation'/name).read_bytes()).hexdigest()for name in ['region_candidates.py','roi10.py','spatial_features.py','image_io.py','rgb_encoding.py']}
    if a.output.exists():raise ValueError('feature output exists')
    if a.rgb_output and a.rgb_output.exists():raise ValueError('RGB feature output exists')
    rows=[json.loads(s) for s in a.index.read_text().splitlines() if s.strip()]
    validate_source_reencoding(rows,a.jpeg_quality)
    profile=SpatialProfile.load();columns=[n for n in candidate_schema(profile)['histograms'] if '.sharpness_' not in n];assert len(columns)==400
    cv2.setNumThreads(1);start=time.monotonic()
    def one(r):
        bgr,digest=read_image(Path('/mnt'),r['image'],cv2.IMREAD_UNCHANGED)
        if digest!=r['expected_sha256']['rgb']:raise ValueError('RGB bytes changed')
        rgb=cv2.cvtColor(bgr[:,:,:3],cv2.COLOR_BGR2RGB)
        if rgb.shape!=(720,1280,3):raise ValueError('fixed front geometry required')
        source_pixels=decoded_pixel_sha256(rgb)
        if a.jpeg_quality is not None:rgb=jpeg_roundtrip_rgb(rgb,a.jpeg_quality)
        summary=extract_candidates(rgb,np.zeros((4,180,320),np.uint8),profile,include_histograms=False)['rgb']if a.rgb_output else None
        return native_histograms(rgb,profile,columns),summary,source_pixels,decoded_pixel_sha256(rgb)
    values=[];summaries=[];source_pixels=[];input_pixels=[]
    with ThreadPoolExecutor(a.workers) as pool:
        for j,x in enumerate(pool.map(one,rows),1):
            values.append(x[0]);summaries.append(x[1]);source_pixels.append(x[2]);input_pixels.append(x[3])
            if j%250==0:print('RGB environment',j,'/',len(rows),'seconds',round(time.monotonic()-start,1),flush=True)
    x=np.stack(values).astype(np.float32);assert np.isfinite(x).all()
    if any(hashlib.sha256((repo/'src/quality_estimation'/name).read_bytes()).hexdigest()!=digest for name,digest in components.items()):raise ValueError('RGB descriptor implementation changed during extraction')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    extra=dict(pixel_sha256=source_pixels,input_pixel_sha256=input_pixels)if a.jpeg_quality is not None else{}
    np.savez_compressed(a.output,X=x,ids=[r['sample_id'] for r in rows],columns=columns,**extra)
    if a.rgb_output:
        a.rgb_output.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(a.rgb_output,rgb=np.stack(summaries),ids=[r['sample_id']for r in rows],columns=candidate_schema(profile)['rgb'],pixel_sha256=source_pixels,input_pixel_sha256=input_pixels)
    a.output.with_suffix('.json').write_text(json.dumps(dict(rows=len(rows),columns=columns,rgb_input_transform=transform,component_sha256=components,numpy=np.__version__,opencv=cv2.__version__,source_index_sha256=hashlib.sha256(a.index.read_bytes()).hexdigest(),feature_sha256=hashlib.sha256(a.output.read_bytes()).hexdigest(),regions_sha256=profile.regions_sha256,uses_GT=False,uses_inference=False,seconds=time.monotonic()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    print('ENVIRONMENT FEATURES COMPLETE',len(rows),x.shape,flush=True)

if __name__=='__main__':main()
