"""Extract pixel-aligned RGB-only context with the clustering fit's NumPy version."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json
import cv2,numpy as np
from common.bridge import sha256_file
from quality_estimation.scene_environment import SceneEnvironment
from quality_estimation.spatial_features import SpatialProfile
from quality_estimation.region_candidates import native_histograms
from quality_estimation.rgb_encoding import jpeg_roundtrip_rgb
from quality_estimation.image_io import decoded_pixel_sha256


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','RGB-manifest','data-root','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--input-transform',required=True,choices=['capture-png-jpeg90','camera-jpeg-once'])
    p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.output.exists()or a.output.with_suffix('.json').exists():raise ValueError('preserve RGB descriptors')
    if not 1<=a.workers<=8:raise ValueError('bounded RGB feature workers required')
    spec=json.loads((a.bundle/'bundle_manifest.json').read_text());path=a.bundle/'environment/environment_manifest.json'
    if sha256_file(path)!=spec['artifact_sha256']['environment/environment_manifest.json']:
        raise ValueError('bundle/environment manifest differs')
    environment=SceneEnvironment(path.parent);reference=environment.spec.get('offline_fit_execution',{}).get('numpy')
    if np.__version__!=reference:raise ValueError('RGB histogram extraction requires fitting NumPy '+str(reference))
    rows=[json.loads(line)for line in a.RGB_manifest.read_text().splitlines()if line.strip()]
    if not rows or len({r['sample_id']for r in rows})!=len(rows):raise ValueError('nonempty unique RGB manifest required')
    if any(set(r)-{'sample_id','image','sha256'}for r in rows):raise ValueError('RGB-only sample_id,image,sha256 input required')
    root=a.data_root.resolve();profile=SpatialProfile.load();cv2.setNumThreads(1)
    def one(row):
        source=(root/row['image']).resolve();source.relative_to(root)
        if sha256_file(source)!=row['sha256']:raise ValueError('RGB input changed')
        data=source.read_bytes()
        if (a.input_transform=='camera-jpeg-once'and not data.startswith(b'\xff\xd8')or
            a.input_transform=='capture-png-jpeg90'and not data.startswith(b'\x89PNG\r\n\x1a\n')):
            raise ValueError('source bytes differ from the declared RGB transform')
        bgr=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape!=(720,1280,3):raise ValueError('fixed front1280x720 RGB required')
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        if a.input_transform=='capture-png-jpeg90':rgb=jpeg_roundtrip_rgb(rgb,90)
        return native_histograms(rgb,profile,environment.hist_columns),decoded_pixel_sha256(rgb)
    with ThreadPoolExecutor(a.workers)as pool:results=list(pool.map(one,rows))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output,ids=np.array([r['sample_id']for r in rows]),X=np.stack([r[0]for r in results]),
        columns=np.array(environment.hist_columns),input_pixel_sha256=np.array([r[1]for r in results]),
        source_image_sha256=np.array([r['sha256']for r in rows]))
    receipt=dict(version='RGB-only-environment-pack-1',rows=len(rows),numpy=np.__version__,opencv=cv2.__version__,
        input_transform=a.input_transform,feature_sha256=sha256_file(a.output),
        source_manifest_sha256=sha256_file(a.RGB_manifest),environment_manifest_sha256=sha256_file(path),
        uses_GT=False,uses_inference=False,uses_simulator_weather_time=False,
        regions_sha256=profile.regions_sha256,source_sha256=sha256_file(Path(__file__)))
    a.output.with_suffix('.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('RGB-ONLY ENVIRONMENT COMPLETE',len(rows),flush=True)


if __name__=='__main__':main()
