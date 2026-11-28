"""Compare equal-budget search traces without changing the adopted model."""
from pathlib import Path
import argparse
import json
import numpy as np
from common.bridge import sha256_file


def summarize(search):
    budget=search['query_budget_per_method_per_seed'];histories=search['histories']
    seeds=search['search_seeds'];paired=[];curves={}
    for seed in seeds:
        matching={v['method']:v for v in histories if v['seed']==seed}
        if set(matching)!={'random','fixed_ei'}:raise ValueError('unmatched search methods')
        if len(matching['random']['initial'])!=4 or matching['random']['initial']!=matching['fixed_ei']['initial']:
            raise ValueError('initial objective designs differ')
        for method,record in matching.items():
            losses=np.asarray(record['losses'],float)
            if len(losses)!=budget or not np.isfinite(losses).all():raise ValueError('invalid query trace')
            curves.setdefault(method,[]).append(np.minimum.accumulate(losses))
        if matching['random']['indices'][:4]!=matching['fixed_ei']['indices'][:4]:raise ValueError('initial objective queries differ')
        paired.append(dict(seed=seed,random_best=float(curves['random'][-1][-1]),
            ei_best=float(curves['fixed_ei'][-1][-1]),ei_minus_random=float(curves['fixed_ei'][-1][-1]-curves['random'][-1][-1])))
    return dict(budget_each=budget,initial_queries_each=4,seeds=seeds,paired=paired,
        mean_ei_minus_random=float(np.mean([r['ei_minus_random']for r in paired])),
        ei_nonworse_seeds=sum(r['ei_minus_random']<=1e-12 for r in paired),
        mean_incumbent={method:np.mean(values,axis=0).tolist()for method,values in curves.items()},
        minimum_incumbent={method:np.min(values,axis=0).tolist()for method,values in curves.items()},
        maximum_incumbent={method:np.max(values,axis=0).tolist()for method,values in curves.items()})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--models',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('preserve prior search diagnostics')
    source=a.models/'fit_complete.json';fit=json.loads(source.read_text());records={}
    for tag,search in fit['search'].items():
        records[tag]=summarize(search)
    result=dict(version='matched-bo-query-diagnostic-1',records=records,
        source_fit_sha256=sha256_file(source),source_sha256=sha256_file(Path(__file__)),
        changes_adopted_parameters=False,reads_development=False,reads_confirmation=False,
        scope='Fit-CV query-count comparison with matched initial evaluations and budgets. Cached objective calls do not establish wall-clock speed. RF has12 possibilities; after12 queries both methods exhaust its grid. Three seeds on one fixed dataset are not independent training trials.')
    a.output.mkdir(parents=True);(a.output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,len(records),figsize=(16,9),layout='constrained',squeeze=False)
    for ax,(tag,record)in zip(axes[0],records.items()):
        x=np.arange(1,record['budget_each']+1)
        for method,color in [('random','#bb8857'),('fixed_ei','#5368b6')]:
            ax.plot(x,record['mean_incumbent'][method],label=method,color=color)
            ax.fill_between(x,record['minimum_incumbent'][method],record['maximum_incumbent'][method],alpha=.15,color=color)
        ax.set(title=tag,xlabel='Objective queries per seed',ylabel='Best buffered-CV balanced Brier (lower is better)');ax.legend()
    fig.suptitle('Offline GP/EI search diagnostic; the frozen runtime is unchanged',fontsize=20)
    for extension in ['png','svg']:fig.savefig(a.output/('query_efficiency.'+extension),dpi=100)
    plt.close(fig);print('MATCHED BO DIAGNOSTIC',[(k,v['mean_ei_minus_random'])for k,v in records.items()],flush=True)


if __name__=='__main__':main()
