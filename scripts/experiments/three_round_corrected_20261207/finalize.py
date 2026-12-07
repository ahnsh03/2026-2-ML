"""Validate the complete 12-arm lineage and export the presentation tables beside the weights."""
from pathlib import Path
import argparse
import csv
import json
import shutil
import time
from hashlib import sha256
from collections import Counter
import subprocess
import sys
from report import main as report,OUT as RESULTS,RUN,ROUNDS,ARMS
from preflight import STUDY,OUT as LOCK,sha,rows
from audit import main as audit
def main(wait):
    if wait:
        while not (RUN/'evaluation/round3/GP/18000/summary.json').is_file():time.sleep(40)
    # Let the live writer publish its final snapshot before sealing the release.
    if wait:
        while True:
            active=False
            for f in Path('/proc').glob('[0-9]*/cmdline'):
                try:
                    parts=f.read_bytes().split(b'\0');cwd=(f.parent/'cwd').resolve()
                    if cwd==STUDY and any(Path(t.decode(errors='replace')).name=='monitor.py' for t in parts):active=True;break
                except (OSError, RuntimeError):continue
            if not active:break
            time.sleep(5)
    report(True);audit()
    provenance=json.loads((RESULTS/'admission_provenance.json').read_text())
    specs=json.loads((LOCK/'experiment.json').read_text());sources=json.loads((LOCK/'sources.json').read_text())['files']
    periods=[];allrows=[]
    for k in ROUNDS:
        for arm in ARMS:
            base=RUN/k/arm;mod=base/'model';r=json.loads((mod/'run.json').read_text())
            summed=json.loads((mod/'summary.json').read_text())
            assert r['protocol_sha256']==specs['protocol_sha256'] and r['initial_checkpoint_sha256']==specs['parent_sha256']
            assert r['artifact_sha256']['new_manifest.jsonl']==provenance[k]['arm_receipts'][arm]['manifest_sha256']
            assert r['artifact_sha256']['replay_manifest.jsonl']==specs['manifest_hashes']['mv6_train']
            assert sum(1 for _ in (mod/'new_manifest.jsonl').open())==4096
            assert len(json.loads((mod/'training_membership.json').read_text()))==30097
            assert r['steps']==18000 and r['seed']==20261205
            for source in ('retrain_streaming.py','adaptation_cache.py','optimizer_schedule.py'):
                assert r['source_sha256'][source]==sources['src/quality_estimation/'+source]
            assert summed['new_draws']==72000 and summed['replay_draws']==72000
            steps=rows(mod/'training_steps.jsonl');assert steps[-1]['step']==18000 and all(x['step']<y['step'] for x,y in zip(steps,steps[1:]))
            periods.append(dict(round=k,arm=arm,optimization_seconds=steps[-1]['elapsed_seconds'],final_loss=summed['last_loss'],trained_checkpoint=r['artifact_sha256']['checkpoint.pt']))
            for n in ('summary.json','training_steps.jsonl','training_membership.json','checkpoint.pt','milestones/step_010000.pt','milestones/step_010000.json'):
                assert sha(mod/n)==r['artifact_sha256'][n]
            for step in ('10000','18000'):
                metrics=json.loads((RUN/'evaluation'/k/arm/step/'summary.json').read_text())
                assert metrics['checkpoint_sha256']==r['artifact_sha256']['checkpoint.pt' if step=='18000' else 'milestones/step_010000.pt']
                assert {name:q['rows'] for name,q in metrics['sets'].items()}=={'confirmation':2160,'general_validation':1260,'mv6_val':1404}
            allrows.append((k,arm))
    for k in ROUNDS:
        q=json.loads((RUN/k/'native_feature_parity.json').read_text())
        assert q['native_target_all_pixels_exact'] and max(q['max_abs_feature_difference'],q['max_abs_environment_difference'])<=1e-6
    assert len(set(allrows))==12
    with (RESULTS/'elapsed.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(periods[0]));w.writeheader();w.writerows(periods)
    plot_env=Path.home()/'.venvs/ml-quality-20261125/bin/python'
    subprocess.run([str(plot_env),str(STUDY/'make_figure.py')],check=True)
    with (RESULTS/'paired.csv').open() as f:paired=list(csv.DictReader(f))
    with (RESULTS/'selection.csv').open() as f:sel=list(csv.DictReader(f))
    findings=[]
    for k in ROUNDS:
        a=max((r for r in paired if r['round']==k),key=lambda r:float(r['confirmation_macro']))
        b=max((r for r in sel if r['round']==k),key=lambda r:int(r['critical_found']))
        findings.append(f"- {k[-1]}회차에서 중요 오류를 가장 많이 회수한 방식은 {b['arm']}({int(b['critical_found']):,}장), 재학습 후 최종 시험 IoU가 가장 높은 방식은 {a['arm']}({float(a['confirmation_macro']):.5f})였다.")
    p=RESULTS/'결과.md';text=p.read_text().split('\n## 회차별 관찰\n',1)[0]
    text+='\n## 회차별 관찰\n\n'+'\n'.join(findings)+'\n\n[발표용 비교 그림](three_round_comparison.png) · [실제 학습 시간](elapsed.csv)\n'
    p.write_text(text)
    export=RUN/'reports';export.mkdir(exist_ok=True)
    paths=[p for p in RESULTS.iterdir() if p.is_file() and p.name not in ('_SUCCESS','progress.json','release.json') and p.suffix in ('.csv','.md','.png','.json')]
    for p in paths:shutil.copyfile(p,export/p.name)
    manifest=dict(verified_training_runs=12,verified_intermediate_checkpoints=12,verified_model_evaluations=25,eval_panels_per_model=3,parent_sha256=specs['parent_sha256'],optimizer_seconds_total=sum(d['optimization_seconds'] for d in periods),experiment_sha256=sha(LOCK/'experiment.json'),snapshot_sha256=sha(LOCK/'execution_sources.tar.gz'),artifacts={p.name:sha(p) for p in sorted(paths)})
    (RESULTS/'release.json').write_text(json.dumps(manifest,indent=2)+'\n')
    shutil.copyfile(RESULTS/'release.json',export/'release.json')
    for name,h in manifest['artifacts'].items():assert sha(export/name)==h
    marker=sha(RESULTS/'release.json')+'\n';(RESULTS/'_SUCCESS').write_text(marker);(export/'_SUCCESS').write_text(marker)
    print('verified 12 final, 12 intermediate, 25 × 3 evaluations',flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');main(parser.parse_args().wait)
