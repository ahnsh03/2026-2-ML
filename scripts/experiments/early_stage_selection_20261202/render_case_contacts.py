"""Render all predeclared RGB/GT/NN examples without favorable-case selection."""
import argparse,json,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    if a.output.exists():raise ValueError('Preserve previous figures')
    index=json.loads((a.cases/'frame_index.json').read_text())
    if not index['primary_counts_exact'] or len(index['cases'])!=12:raise ValueError('Expected twelve exact-count cases')
    a.output.mkdir(parents=True)
    names=['Sunny','Cloudy','Foggy','Storm','Rainy','Snowy']
    layers=[('rgb.png','RGB'),('GT_classes.png','Simulator Semantic GT'),('parent_classes.png','Original-v6 NN'),('random_classes.png','Uniform-curated NN'),('GP_classes.png','GP-curated NN')]
    receipt=[]
    for w in range(6):
        cases=sorted([r for r in index['cases']if r['weather']==w],key=lambda r:r['hour'])
        if [r['hour']for r in cases]!=[1,13]:raise ValueError('Fixed1h/13h examples required')
        fig,axes=plt.subplots(2,5,figsize=(16,4.5),constrained_layout=True)
        for i,case in enumerate(cases):
            for j,(file,label)in enumerate(layers):
                path=a.cases/case['case']/file
                if hashlib.sha256(path.read_bytes()).hexdigest()!=case['files'][file]['sha256']:raise ValueError('Verified case layer changed')
                im=Image.open(path)
                if im.size!=(640,360):raise ValueError('Aspect or GT dimensions differ')
                axes[i,j].imshow(im,interpolation='nearest');axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
                if j==0:axes[i,j].set_ylabel(f'{case["hour"]:02d}:00',fontsize=10)
                title=label
                key={2:'parent',3:'random',4:'GP'}.get(j)
                if key:title+=f' | IoU {case["models"][key]["lane_IoU"]:.3f}'
                axes[i,j].set_title(title,fontsize=8)
        fig.suptitle(names[w]+' | fixed Site0, both predeclared hours',fontsize=12)
        fig.text(.5,-.025,'All cases retained. White/yellow are lane markings; red is stopline, excluded from the lane IoU.\n'
                 'Raw simulator GT is not human visibility truth. NN labels name the admission policy, not a GP segmentation model.',ha='center',fontsize=8)
        path=a.output/f'weather_{w}_fixed_day_night.png';fig.savefig(path,dpi=180,bbox_inches='tight',facecolor='white');plt.close(fig)
        receipt.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),cases=[r['case']for r in cases]))
    (a.output/'receipt.json').write_text(json.dumps(dict(version='all-fixed-case-contacts-1',figures=receipt,all_twelve_cases_shown=True),indent=2)+'\n')


if __name__=='__main__':main()
