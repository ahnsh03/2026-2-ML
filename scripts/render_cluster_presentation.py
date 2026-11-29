#!/usr/bin/env python3
"""Presentation figures of real, frozen clusters; never refit or change membership."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import cv2
import joblib
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from threadpoolctl import threadpool_limits

from quality_estimation.image_io import read_image,decoded_pixel_sha256
from quality_estimation.rf_environment import align_histograms,photo12
from quality_estimation.scene_environment import PHOTO_COLUMNS,photo_summary
from run_rf_environment_ablation import read,save,sha,load_pack


WEATHER=['Sunny','Cloudy','Foggy','Storm','Rainy','Snowy']
WC=['#E4AB35','#8796AC','#61B6AE','#7160A6','#4787D6','#A4C9DF']
PAPER='#F4F6FA';INK='#17243A';MUTED='#65738A';BORDER='#DCE3EE'
COLORS=[plt.colormaps['tab20'](i)for i in range(16)]


def text(fig,x,y,value,size=12,weight='normal',color=INK,**kwargs):
    fig.text(x,y,value,fontsize=size,fontweight=weight,color=color,**kwargs)


def header(fig,kicker,title,subtitle):
    text(fig,.045,.956,kicker,11,'bold','#3268D7')
    text(fig,.045,.907,title,27,'bold')
    text(fig,.045,.867,subtitle,11,color=MUTED)


def footer(fig,extra=''):
    text(fig,.045,.022,'Historical r2 study · 590 frames · classifier-assisted photo12 · frozen cluster assignments'+extra,8,color=MUTED)


def export(fig,out,name,*,vector=False):
    fig.savefig(out/(name+'.png'),dpi=200,facecolor=fig.get_facecolor())
    if vector:fig.savefig(out/(name+'.svg'),facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--rf-study',type=Path,required=True)
    p.add_argument('--rgb-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=False)
    if (a.study/'_SUCCESS').read_text().strip()!=sha(a.study/'artifacts.json'):raise ValueError('incomplete cluster study')
    for name,digest in read(a.study/'artifacts.json').items():
        if sha(a.study/name)!=digest:raise ValueError('frozen cluster evidence changed')
    rf=a.rf_study/'run';inputs=a.rf_study/'inputs';protocol=read(rf/'protocol.json')
    for name,digest in read(rf/'artifacts.json').items():
        if sha(rf/name)!=digest:raise ValueError('frozen context changed')
    packpath=next(Path(name)for name in protocol['input_sha256']if name.endswith('/confirmation.npz'))
    if sha(packpath)!=protocol['input_sha256'][str(packpath)]:raise ValueError('confirmation input changed')
    pack=load_pack(packpath);schema=read(inputs/'schema.json');context=joblib.load(rf/'context_models.joblib')
    with np.load(inputs/'confirmation_histograms.npz')as z:
        assert z['columns'].tolist()==context['columns']
        hist=align_histograms(pack['ids'],z['ids'],z['X'])
    probs={n:m.predict_proba(hist)for n,m in context['classifiers'].items()}
    photo=photo_summary(pack['rgb'][:,[schema['rgb'].index(n)for n in PHOTO_COLUMNS]])
    embedding=photo12(probs['weather'],probs['presence'],photo,context['photo_scaler'].mean_,context['photo_scaler'].scale_)
    with np.load(rf/'cross_fitted_context.npz')as z:train_embedding=z['photo12'].copy()
    representatives=list(csv.DictReader((a.study/'representatives.csv').open()))
    metrics=list(csv.DictReader((a.study/'cluster_metrics.csv').open()))
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','font.size':10})
    provenance={'source_study_summary_sha256':sha(a.study/'summary.json'),
        'source_representatives_sha256':sha(a.study/'representatives.csv'),
        'same_images_and_membership':True,'image_edits':'Only figure layout/display scaling. No cropping, retouching, exposure changes or image synthesis.',
        'projection':'PCA fit on original training embedding only, not chosen among multiple projections. Labels remain original high-dimensional e-means/KMeans assignments.',
        'display_order':'Sort all16 clusters by post-hoc dominant SDK weather, then cluster ID. Mixed clusters remain visible. Display sorting changes no sample choices.',
        'image_receipts':[],'methods':{}}
    for method,label in [('emeans','e-means'),('kmeans','KMeans')]:
        with np.load(rf/'clusters'/f'{method}_281128.npz')as z:
            active=z['active'].copy();centers=z['centers'].copy()
        distance=cdist(embedding[:,active],centers);groups=distance.argmin(1)
        fixed=read(a.study/'choices_frozen.json')['representatives'][method]
        imgs={};records={}
        for row in representatives:
            if row['method']!=method:continue
            g=int(row['cluster']);rank=int(row['rank']);index=int(np.flatnonzero(pack['ids']==row['sample_id'])[0])
            assert groups[index]==g and index==fixed[str(g)][rank-1]
            bgr,digest=read_image(a.rgb_root,row['image_relative'],cv2.IMREAD_COLOR);rgb=bgr[:,:,::-1]
            if digest!=row['image_sha256']or decoded_pixel_sha256(rgb)!=row['pixel_sha256']:
                raise ValueError('source RGB differs')
            imgs[g,rank]=rgb;records[g,rank]=row
            provenance['image_receipts'].append(dict(method=method,cluster=g,rank=rank,sample_id=row['sample_id'],sha256=digest))
        weather=np.array([[int(((groups==g)&(pack['weather']==w)).sum())for w in range(6)]for g in range(16)])
        hours=sorted(np.unique(pack['hour']).astype(int).tolist())
        clock=np.array([[int(((groups==g)&(pack['hour']==h)).sum())for h in hours]for g in range(16)])
        counts=weather.sum(1);dominant=weather.argmax(1);fraction=weather.max(1)/counts
        order=sorted(range(16),key=lambda g:(int(dominant[g])if fraction[g]>=.65 else 6,g))
        row_metric=next(v for v in metrics if v['method']==method and v['cohort']=='confirmation')
        # Overview: show every cluster, not a selected set of success examples.
        fig=plt.figure(figsize=(20,11.25),facecolor=PAPER)
        header(fig,'ENVIRONMENT CLUSTERING',f'{label}: similar scenes, grouped',
               'One nearest actual frame from every cluster. Weather descriptions below summarize all members, not only the example.')
        for pos,g in enumerate(order):
            row,col=divmod(pos,4);left=.045+col*.235;top=.812-row*.188
            card=FancyBboxPatch((left-.003,top-.168),.221,.183,boxstyle='round,pad=.004,rounding_size=.006',
                transform=fig.transFigure,facecolor='white',edgecolor=BORDER,linewidth=.6,zorder=0)
            fig.add_artist(card)
            ax=fig.add_axes([left,top-.15,.215,.15],zorder=1);ax.imshow(imgs[g,1]);ax.axis('off')
            # Inset labels stay outside the source-image panel.
            text(fig,left+.005,top+.007,f'C{g:02}',11,'bold',COLORS[g])
            text(fig,left+.205,top+.007,f'{int(counts[g])} frames',9,color=MUTED,ha='right')
            desc=(WEATHER[int(dominant[g])]+f' {fraction[g]:.0%}')if fraction[g]>=.65 else'Mixed · largest weather share '+f'{fraction[g]:.0%}'
            text(fig,left+.005,top-.163,desc,9,'bold'if fraction[g]<.65 else'normal',MUTED)
        footer(fig,' · all16 groups shown; descriptive examples')
        export(fig,out,method+'_overview')
        # Larger 3-image rows for actual within-cluster visual similarity.
        for page in range(4):
            fig=plt.figure(figsize=(20,11.25),facecolor=PAPER)
            header(fig,'WITHIN-CLUSTER EXAMPLES',label+': three nearest frames per group',
                   'Same nearest-center rule for every group. No example selected using weather, time or error labels.')
            for row,g in enumerate(order[page*4:page*4+4]):
                top=.81-row*.187
                text(fig,.045,top-.025,f'C{g:02}',22,'bold',COLORS[g])
                text(fig,.045,top-.057,f'{int(counts[g])} frames',10,color=MUTED)
                desc=WEATHER[int(dominant[g])]if fraction[g]>=.65 else'Mixed'
                text(fig,.045,top-.087,desc+f' · {fraction[g]:.0%}',10,color=MUTED)
                for j in range(3):
                    ax=fig.add_axes([.18+j*.26,top-.15,.25,.15]);ax.imshow(imgs[g,j+1]);ax.axis('off')
                    rec=records[g,j+1]
                    text(fig,.185+j*.26,top-.165,f'Nearest {j+1} · {WEATHER[int(rec["weather"])]} · {int(rec["hour"]):02}:00',8,color=MUTED)
            footer(fig,' · nearest frames may share nearby positions')
            export(fig,out,f'{method}_examples_{page+1:02}')
        # Projection: training-only PCA; never rerun clustering in2D.
        pca=PCA(2,svd_solver='full').fit(train_embedding[:,active])
        xy=pca.transform(embedding[:,active]);center_xy=pca.transform(centers)
        variance=float(pca.explained_variance_ratio_.sum())
        provenance['methods'][method]=dict(display_order=order,frames=len(groups),clusters=16,
            pca_training_variance_explained=variance,source_metrics=row_metric,
            projected_assignments_sha256=__import__('hashlib').sha256(groups.tobytes()).hexdigest())
        fig=plt.figure(figsize=(16,9),facecolor=PAPER)
        header(fig,'FEATURE-SPACE VIEW',label+': where the groups sit',
               f'All590 frames, colored by their original cluster. Training-fit PCA shows {variance:.1%} of training feature variance.')
        ax=fig.add_axes([.065,.13,.64,.65],facecolor='white')
        for g in range(16):
            mask=groups==g
            ax.scatter(xy[mask,0],xy[mask,1],s=21,alpha=.68,c=[COLORS[g]],edgecolors='none',rasterized=True)
        ax.set_xlabel('Principal component 1',color=MUTED);ax.set_ylabel('Principal component 2',color=MUTED)
        ax.spines[['left','bottom']].set_color(BORDER);ax.tick_params(colors=MUTED);ax.grid(alpha=.08)
        # Move labels only to avoid collisions; every plotted point and center stays fixed.
        fig.canvas.draw();placed=[]
        from matplotlib.transforms import Bbox
        for g in range(16):
            px,py=ax.transData.transform(center_xy[g]);offset=(4,4)
            for dx,dy in [(4,4),(8,22),(8,-22),(-26,16),(-26,-20),(24,32),(-32,32),(24,-32)]:
                bx=px+dx*fig.dpi/72;by=py+dy*fig.dpi/72
                box=Bbox.from_bounds(bx-3,by-5,27,21)
                if not any(box.overlaps(old)for old in placed):offset=(dx,dy);placed.append(box);break
            ax.annotate(f'{g:02}',center_xy[g],xytext=offset,textcoords='offset points',fontsize=8,fontweight='bold',color=INK,
                bbox=dict(boxstyle='round,pad=.2',facecolor='white',edgecolor=COLORS[g],alpha=.92),
                arrowprops=dict(arrowstyle='-',color=COLORS[g],linewidth=.7))
        text(fig,.755,.75,'16 clusters',21,'bold');text(fig,.755,.715,'590 actual frames',12,color=MUTED)
        text(fig,.755,.63,f'{float(row_metric["silhouette"]):.3f}',25,'bold');text(fig,.755,.595,'Silhouette · original feature space',10,color=MUTED)
        text(fig,.755,.515,f'{float(row_metric["seed_ari"]):.3f}',25,'bold');text(fig,.755,.48,'Assignment stability ·3 seeds (ARI)',10,color=MUTED)
        text(fig,.755,.38,'Read the projection carefully',11,'bold')
        text(fig,.755,.345,'2D overlap can hide separation\nin the full feature space.\nNo points were moved to improve\nthe visual separation.',10,color=MUTED,linespacing=1.65,va='top')
        footer(fig,' · supervised classifier outputs are part of photo12')
        export(fig,out,method+'_feature_space',vector=True)
        # Composition: weather bars + time heatmap, no dense grid of zeros.
        fig=plt.figure(figsize=(16,9),facecolor=PAPER)
        header(fig,'COMPLETE CLUSTER COMPOSITION',label+': weather and time inside each group',
               'All members included. These are post-hoc SDK summaries; one cluster need not equal one weather or one hour.')
        weather_fraction=weather/counts[:,None];time_fraction=clock/counts[:,None]
        ax=fig.add_axes([.115,.15,.48,.65],facecolor=PAPER);lefts=np.zeros(16);positions=np.arange(16)
        for w in range(6):
            values=weather_fraction[order,w]
            ax.barh(positions,values,left=lefts,height=.7,color=WC[w],edgecolor=PAPER,label=WEATHER[w])
            for pos,value in enumerate(values):
                if value>=.17:ax.text(lefts[pos]+value/2,pos,f'{value:.0%}',ha='center',va='center',fontsize=8,color='white'if w in [1,3,4]else INK)
            lefts+=values
        ax.set_yticks(positions,[f'C{g:02}  ·  n={int(counts[g])}'for g in order]);ax.set_ylim(15.5,-.5)
        ax.set_xlim(0,1);ax.set_xticks([0,.25,.5,.75,1],['0','25','50','75','100%']);ax.set_xlabel('Weather share within cluster',color=MUTED)
        ax.spines[['left','bottom']].set_visible(False);ax.tick_params(length=0,colors=MUTED)
        ax.legend(loc='upper left',bbox_to_anchor=(-.01,-.09),ncol=6,frameon=False,fontsize=8,handlelength=1.2,columnspacing=1.1)
        clock_ax=fig.add_axes([.67,.15,.25,.65])
        im=clock_ax.imshow(time_fraction[order],aspect='auto',cmap='Blues',vmin=0,vmax=1)
        clock_ax.set_yticks([]);clock_ax.set_xticks(range(len(hours)),[f'{h:02}:00'for h in hours]);clock_ax.tick_params(length=0,colors=MUTED)
        clock_ax.spines[['left','right','bottom','top']].set_visible(False);clock_ax.set_xlabel('Time share within cluster',color=MUTED)
        for pos,g in enumerate(order):
            for j in range(len(hours)):
                value=time_fraction[g,j]
                if value>0:clock_ax.text(j,pos,f'{value:.0%}',ha='center',va='center',fontsize=8,color='white'if value>.5 else INK)
        footer(fig,' · color saturation in the right panel denotes within-cluster proportion')
        export(fig,out,method+'_composition',vector=True)
    shutil.copy2(Path(__file__),out/'render_cluster_presentation.py')
    save(out/'provenance.json',provenance)
    save(out/'artifacts.json',{p.name:sha(p)for p in sorted(out.iterdir())if p.is_file()})
    (out/'_SUCCESS').write_text(sha(out/'artifacts.json')+'\n')
    print('COMPLETE',out)


if __name__=='__main__':
    with threadpool_limits(limits=1):main()
