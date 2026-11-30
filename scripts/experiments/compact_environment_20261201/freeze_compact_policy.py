"""Freeze the compact policy with complete, verified quality-location geography."""
from pathlib import Path
import argparse,json,subprocess,sys
from common.bridge import sha256_file
from quality_estimation.confirmation_geography import validate_recipe
from scripts.experiments.visibility_cycle_20261130.freeze_policy import verify


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--verify',type=Path);p.add_argument('--recipe',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.verify:
        if a.recipe or a.output:raise ValueError('choose verification or new freeze')
        spec=verify(a.verify,a.repo);result=validate_recipe(spec)
        if not result['passed']:raise ValueError('frozen geography no longer qualifies')
        print('COMPACT POLICY/GEOGRAPHY FREEZE VERIFIED',spec['frozen_utc'],flush=True);return
    if not a.recipe or not a.output:p.error('--recipe and --output required')
    spec=json.loads(a.recipe.read_text());result=validate_recipe(spec)
    if not result['passed']:raise ValueError('new planned geography failed: '+str(result['failed_checks']))
    pinned={str(Path(p).resolve())for p in spec['additional_artifacts']}
    references=json.loads(Path(spec['geography_spec']).read_text())
    required=[Path(spec['geography_spec']),*[Path(r['path'])for r in references['historical_packs']+references['prior_plans']]]
    required+=list((a.repo/'scripts/experiments/compact_environment_20261201').glob('*.py'))
    if any(str(p.resolve())not in pinned for p in required):
        raise ValueError('pin complete geometry references and compact scientific tools')
    subprocess.run([sys.executable,'-B',str(a.repo/'scripts/experiments/visibility_cycle_20261130/freeze_policy.py'),
        '--repo',str(a.repo),'--recipe',str(a.recipe),'--output',str(a.output)],check=True)
    receipt=a.output.with_name(a.output.stem+'.geography.json')
    receipt.write_text(json.dumps(dict(result,freeze_sha256=sha256_file(a.output)),indent=2)+'\n')


if __name__=='__main__':main()
