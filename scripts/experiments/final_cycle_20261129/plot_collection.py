"""Render source-checked RGB coverage and the unchanged complete ROI9 partition."""
from pathlib import Path
import argparse,json
import cv2,numpy as np
from common.bridge import sha256_file
from quality_estimation.spatial_features import SpatialProfile

WEATHER=['Sunny','Cloudy','Foggy','Storm','Rainy','Snowy']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve the earlier collection illustration')
    plan=json.loads((a.study/'adaptation/plan_frozen.json').read_text());route=plan['routes'][0]['route_id'];lookup={}
    for success in(a.study/'adaptation/runs').glob('*/_SUCCESS'):
        summary=json.loads((success.parent/'summary.json').read_text())
        if summary['route_id']!=route:continue
        index=json.loads((success.parent/'index.json').read_text());row=next(iter(index.values()))['rows'][0]
        path=a.study/row['image']
        if sha256_file(path)!=row['expected_sha256']['rgb']:raise ValueError('illustration RGB source changed')
        rgb=cv2.cvtColor(cv2.imread(str(path),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        if rgb.shape!=(720,1280,3):raise ValueError('source image geometry differs')
        lookup[summary['weather'],summary['hour']]=(row,rgb)
    hours=sorted({h for _,h in lookup})
    if len(hours)!=8 or len(lookup)!=48:raise ValueError('complete six-weather/eight-hour route required')
    a.output.mkdir(parents=True);outputs={}
    def write(name,rgb):
        path=a.output/name
        if not cv2.imwrite(str(path),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)):raise ValueError('figure write failed')
        outputs[name]=sha256_file(path)
    canvas=np.full((1080,1920,3),247,np.uint8)
    cv2.putText(canvas,'RGB coverage: same planned start, six weather presets and eight hours',(20,34),cv2.FONT_HERSHEY_SIMPLEX,.8,(15,32,65),2,cv2.LINE_AA)
    for weather in range(6):
        for col,hour in enumerate(hours):
            x,y=col*240,54+weather*171
            cv2.putText(canvas,f'{WEATHER[weather]} / {hour:02d}h',(x+8,y+23),cv2.FONT_HERSHEY_SIMPLEX,.52,(20,40,70),1,cv2.LINE_AA)
            canvas[y+36:y+171,x:x+240]=cv2.resize(lookup[weather,hour][1],(240,135),interpolation=cv2.INTER_AREA)
    write('01_environment_rgb_grid.png',canvas)
    examples=[(0,13),(1,7),(4,21),(5,5)];canvas=np.zeros((720,1280,3),np.uint8)
    for i,(weather,hour)in enumerate(examples):
        image=cv2.resize(lookup[weather,hour][1],(640,360),interpolation=cv2.INTER_AREA);image[:28]=0
        cv2.putText(image,f'{WEATHER[weather]} / {hour:02d}h - source RGB',(10,20),cv2.FONT_HERSHEY_SIMPLEX,.58,(255,255,255),1,cv2.LINE_AA)
        y,x=(i//2)*360,(i%2)*640;canvas[y:y+360,x:x+640]=image
    write('02_environment_examples_16x9.png',canvas)
    profile=SpatialProfile.load();rgb=lookup[0,13][1];palette=np.array([[90,170,255],[55,125,225],[180,125,245],[135,85,215],[80,195,155],[40,150,120],[245,180,80],[235,135,45],[225,100,135]],np.uint8)
    overlay=np.rint(rgb*.78+palette[profile.native]*.22).astype(np.uint8)
    names=['Upper-top L','Upper-top R','Horizon L','Horizon R','Far L','Far R','Near L','Near R','Hood']
    for i,name in enumerate(names):
        mask=(profile.native==i).astype(np.uint8);contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay,contours,-1,(255,255,255),2)
        yy,xx=np.nonzero(mask);cx,cy=int(xx.mean()),int(yy.mean());label=f'{i+1} {name}'
        width=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.65,2)[0][0]
        x=max(5,min(1280-width-5,cx-width//2));y=max(25,min(710,cy))
        cv2.rectangle(overlay,(x-3,y-20),(x+width+3,y+6),(15,25,40),-1)
        cv2.putText(overlay,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
    write('03_roi9_overlay_16x9.png',overlay)
    positions=np.array([row['xy']for row,_ in lookup.values()]);center=np.median(positions,axis=0)
    receipt=dict(route=route,source_role='adaptation candidate pool; not independent confirmation',source_rows=48,
        weather=list(range(6)),hours=hours,maximum_first_frame_distance_from_median_m=float(np.linalg.norm(positions-center,axis=1).max()),
        source_sha256=sha256_file(Path(__file__)),profile=profile.version,regions_sha256=profile.regions_sha256,
        source_images={row['sample_id']:row['expected_sha256']['rgb']for row,_ in lookup.values()},
        figure_sha256=outputs,all_image_and_composite_aspect_ratios='16:9; preserve proportions',
        scope='True source RGB only. ROI colors are a display overlay, not Semantic GT or perception output. Same planned start does not mean exact pose/exposure identity.')
    (a.output/'collection_figures.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print('COLLECTION FIGURES',outputs,flush=True)


if __name__=='__main__':main()
