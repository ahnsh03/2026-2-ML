import csv,hashlib,json
from pathlib import Path
here=Path(__file__).resolve().parent
source=here.parent/'three_round_corrected_20261207'
disk=Path('/mnt/d/MORAI-Experiments/runs/three-round-corrected-20261207')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(path,obj):
    new=json.dumps(obj,ensure_ascii=False,indent=2)+'\n'
    if path.exists():assert path.read_text()==new
    else:path.write_text(new)
release=json.loads((source/'results/release.json').read_text())
for name,digest in release['artifacts'].items():assert sha(source/'results'/name)==digest
audited=[]
for row in csv.DictReader((source/'results/weights.csv').open()):
    if row['step']!='18000':continue
    k,a=row['round'],row['arm'];p=Path(row['checkpoint'])
    assert sha(p)==row['checkpoint_sha256'] and sha(p.parent/'run.json')==row['verified_run_sha256']==(p.parent/'_SUCCESS').read_text().strip()
    ev=disk/'evaluation'/k/a/'18000';s=json.loads((ev/'summary.json').read_text())
    assert s['checkpoint_sha256']==sha(p) and s['sets']['confirmation']['rows']==2160 and len(s['sets']['confirmation']['cells'])==432 and s['sets']['mv6_val']['rows']==1404
    for panel,v in s['sets'].items():assert sha(ev/(panel+'.npz'))==v['frames_sha256']
    audited.append(dict(round=k,arm=a,weights=sha(p),evaluated=sha(ev/'summary.json'),parent=row['initial_sha256'],admissions=row['admitted_sha256']))
assert len(audited)==12
write(here/'locked/independent_audit.json',audited)
write(here/'locked/experiment.json',dict(independent_protocol=release['experiment_sha256'],source_audit_sha=sha(here/'locked/independent_audit.json'),rounds=[1,2,3],budget_each=4096,arms=['Random','OLS','RF','GP'],parent='own previous final step 18000; round1 is a reference to the independent trial',batch='4 new + 4 cycling uniform from complete original + all own previous admissions, distill from own parent',optimizer='same reference protocol 18k steps, seed 20261205, same fresh optimizer each update',blind='candidate branch only reads JPEG90/RGB and own-parent outputs (no GT fields); lock selection JSON + SHA before evaluation or mask join; random same seeded manifest IDs as independent',prior_labels='only own previous admissions, recompute 28 features and corrected 4 targets with own parent; candidate does not enter fitting/calibration. Fold f tests candidate roads assigned f; past eligible fit folds exclude f and (f+1)%5; calibration uses (f+1)%5; train up to 1400 stratified link/stratum seed 260512+f as in independent. Past calibration uses all available in that fold. No model or policy search.',preregistration='photometric8 e-means assignments and cutoffs 0.50/0.70/0.70/0.60, historic GP parameters per fold, RF/OLS hyperparameters, posterior-mean ranking and gate/backfill tie ordering identical to independent. No ranking-dependent tuning. Same previously approved ROI9 and corrected GT.',endpoints='confirmation 2160, 432 cells equal; original retention 1404 pooled, general validation 1260 secondary; use fixed final 18k, carry forward even if performance falls',reporting='one seed. Model-specific candidate error targets may change after retraining; cumulative efficacy evaluated on common fixed test. At 10:00 KST snapshot available numbers if still running.'))
print('verified independent final checkpoints and all 36 final panels; locked cumulative policy')
