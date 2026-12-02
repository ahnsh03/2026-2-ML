"""Plot every first-seed admission policy from a sealed descriptive audit."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostics',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    if a.output.exists():raise ValueError('Preserve previous figures')
    data=list(csv.DictReader((a.diagnostics/'bank_diagnostics.csv').open()))
    a.output.mkdir(parents=True)
    arms=['UniformRandom','GPQuality','RGBBalancedRandom','GPBalanced']
    labels=['Pool uniform','GP whole-quality','RGB balanced random','RGB balanced GP']
    lookup={r['bank']:r for r in data}
    metrics=[('nominal17_through05_fraction','Nominal 17:00–05:00 fraction',100,'% of selected frames'),
             ('effective_site_weather_hour_cells','Effective capture-condition count',1,'1 / sum(condition fraction squared)'),
             ('pool_to_bank_GP_input_distance_p90','90th percentile pool-to-bank distance',1,'Standardized GP-input RMS distance'),
             ('GP_mean_estimated_IoU','Mean predicted IoU of selected frames',1,'Frozen original-v6 GP estimate (28 features)')]
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.8),constrained_layout=True)
    for ax,(field,title,mult,ylabel)in zip(axes.flat,metrics):
        for j,(budget,colour)in enumerate([(512,'#317eaa'),(2048,'#d09b47')]):
            values=[float(lookup[f'{arm}_b{budget}_r0_RGB'][field])*mult for arm in arms]
            ax.bar(np.arange(4)+(j-.5)*.36,values,width=.34,color=colour,label=f'{budget} masks')
        ax.set(xticks=range(4),xticklabels=labels,title=title,ylabel=ylabel)
        ax.tick_params(axis='x',rotation=18,labelsize=8)
        ax.spines[['top','right']].set_visible(False)
    axes[0,0].set_ylim(0,100);axes[1,1].set_ylim(0,1);axes[0,0].legend(frameon=False)
    fig.suptitle('Sealed admission composition and GP-input coverage: all four policies',fontsize=13)
    fig.text(.5,-.018,'Simulator-hour bins are descriptive metadata, not measured darkness or human failure labels.\n'
             'Feature distances/capture-condition counts are not semantic diversity or a causal explanation of retraining gain.',ha='center',fontsize=8)
    for ext in ['png','svg']:fig.savefig(a.output/f'09_admission_composition.{ext}',dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    receipt=dict(version='admission-composition-figures-1',diagnostics_sha256=hashlib.sha256((a.diagnostics/'bank_diagnostics.csv').read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),uses_new_confirmation_GT=False,all_first_seed_policies_and_budgets_shown=True)
    (a.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':main()
