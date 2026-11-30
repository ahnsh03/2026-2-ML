"""Bind complete location references before a new offline confirmation."""
from pathlib import Path
import argparse,json,subprocess,sys
from quality_estimation.confirmation_geography import validate_recipe
from scripts.experiments.visibility_cycle_20261130.freeze_offline_priority import verify


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--verify',type=Path);p.add_argument('--recipe',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.verify:
        if a.recipe or a.output:raise ValueError('choose verification or a new freeze')
        spec=verify(a.verify,a.repo);result=validate_recipe(spec)
        if not result['passed']:raise ValueError('frozen planned geography no longer qualifies: '+str(result['failed_checks']))
        print('GEOGRAPHIC OFFLINE FREEZE VERIFIED',spec['frozen_utc'],flush=True);return
    if not a.recipe or not a.output:p.error('--recipe and --output required')
    spec=json.loads(a.recipe.read_text());result=validate_recipe(spec)
    if not result['passed']:raise ValueError('planned location separation failed: '+str(result['failed_checks']))
    pinned=set(map(str,map(lambda p:Path(p).resolve(),spec['additional_artifacts'])))
    if str(Path(spec['geography_spec']).resolve())not in pinned:raise ValueError('pin the geography specification')
    references=json.loads(Path(spec['geography_spec']).read_text())
    for entry in references['historical_packs']+references['prior_plans']:
        if str(Path(entry['path']).resolve())not in pinned:raise ValueError('pin every historical location reference')
    tool=Path(__file__).with_name('freeze_offline_priority.py')
    subprocess.run([sys.executable,'-B',str(tool),'--repo',str(a.repo),'--recipe',str(a.recipe),'--output',str(a.output)],check=True)
    a.output.with_name(a.output.stem+'.geography.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
