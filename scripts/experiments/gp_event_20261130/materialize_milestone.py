"""Expose an executed fixed-step snapshot as a verified development candidate.

The completed source execution and its original protocol remain unchanged.
This candidate records both the full execution budget and selected weight step.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os,shutil
from common.bridge import sha256_file
from quality_estimation.perception_identity import load_adaptation,identity_from_adaptation
from quality_estimation.training_exposure import checkpoint_exposure


def materialize(source,output,step):
    source=Path(source).resolve();output=Path(output)
    _,run,_=load_adaptation(source)
    name='milestones/step_'+str(step).zfill(6)
    checkpoint=source/(name+'.pt');receipt=json.loads((source/(name+'.json')).read_text())
    if(receipt['step']!=step or receipt['checkpoint_sha256']!=sha256_file(checkpoint)
       or receipt['protocol_sha256']!=run['protocol_sha256']or step>=run['steps']):
        raise ValueError('not an executed preregistered intermediate checkpoint')
    if output.exists():raise ValueError('preserve a previously materialized candidate')
    output.mkdir(parents=True)
    def link(origin,destination):
        destination.parent.mkdir(parents=True,exist_ok=True)
        try:os.link(origin,destination)
        except OSError:shutil.copyfile(origin,destination)
        if sha256_file(origin)!=sha256_file(destination):raise ValueError('candidate artifact copy differs')
    files=[]
    for relative in run['artifact_sha256']:
        if relative in ['checkpoint.pt','summary.json']or relative.startswith('milestones/'):continue
        link(source/relative,output/relative);files.append(relative)
    link(checkpoint,output/'checkpoint.pt');files.append('checkpoint.pt')
    link(source/'run.json',output/'source_execution_run.json');files.append('source_execution_run.json')
    link(source/(name+'.json'),output/'selected_checkpoint_receipt.json');files.append('selected_checkpoint_receipt.json')
    exposure=checkpoint_exposure(source,step)
    (output/'selected_exposure.json').write_text(json.dumps(exposure,indent=2,allow_nan=False)+'\n')
    files.append('selected_exposure.json')
    history=[json.loads(v)for v in (source/'training_steps.jsonl').read_text().splitlines()]
    exact=next(v for v in history if v['step']==step)
    summary=json.loads((source/'summary.json').read_text())
    summary.update(checkpoint_sha256=sha256_file(checkpoint),selected_checkpoint_step=step,
        completed_source_execution_steps=run['steps'],selected_checkpoint_active_seconds=exact['elapsed_seconds'],
        selected_checkpoint_training_loss=exact['losses']['loss'],
        source_execution_run_sha256=sha256_file(source/'run.json'),
        scope='Full execution statistics stay as recorded; deployed weights are this explicit fixed-step snapshot.')
    (output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');files.append('summary.json')
    metadata=dict(run,checkpoint_sha256=sha256_file(checkpoint),selected_checkpoint_step=step,
        completed_source_execution_steps=run['steps'],source_execution_run_sha256=sha256_file(source/'run.json'),
        materialized_utc=datetime.now(timezone.utc).isoformat(),
        materializer_sha256=sha256_file(Path(__file__)),
        selection='Predeclared checkpoint candidate evaluated on latest development, never fresh confirmation',
        artifact_sha256={relative:sha256_file(output/relative)for relative in files})
    (output/'run.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')
    (output/'_SUCCESS').write_text(sha256_file(output/'run.json')+'\n')
    load_adaptation(output)
    return identity_from_adaptation(output)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--step',type=int,required=True);a=p.parse_args()
    print(json.dumps(materialize(a.source,a.output,a.step),allow_nan=False))


if __name__=='__main__':main()
