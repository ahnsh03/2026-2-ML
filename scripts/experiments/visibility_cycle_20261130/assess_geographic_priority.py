"""Check actual captured positions before scoring a geographically held-out cohort."""
from pathlib import Path
import argparse,json,subprocess,sys
import numpy as np
from common.bridge import sha256_file
from quality_estimation.confirmation_geography import validate
from scripts.experiments.visibility_cycle_20261130.freeze_offline_priority import verify


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['freeze','pack','dense','environment','registry','components','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();repo=Path(__file__).resolve().parents[3]
    if a.output.exists():raise ValueError('preserve assessments')
    spec=verify(a.freeze,repo)
    if str(Path(spec['geography_spec']).resolve())not in spec['artifact_sha256']:
        raise ValueError('geography was not pinned before capture')
    with np.load(a.pack)as z:result=validate(z['xy'],z['site'],spec['geography_spec'])
    if not result['passed']:raise ValueError('actual location separation failed: '+str(result['failed_checks']))
    stage=a.output.with_name(a.output.name+'.geographic-staging')
    if stage.exists():raise ValueError('preserve earlier assessment staging')
    command=[sys.executable,'-B',str(Path(__file__).with_name('assess_offline_priority.py'))]
    for name in ['freeze','pack','dense','environment','registry','components']:command+=['--'+name,str(getattr(a,name))]
    subprocess.run(command+['--output',str(stage)],check=True)
    (stage/'geography.json').write_text(json.dumps(result,indent=2)+'\n');path=stage/'summary.json';report=json.loads(path.read_text())
    report.update(quality_location_geography_passed=True,source_geography_assessment_sha256=sha256_file(stage/'geography.json'),geographic_assessment_wrapper_sha256=sha256_file(Path(__file__)))
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');(stage/'_SUCCESS').write_text(sha256_file(path)+'\n')
    verify(a.freeze,repo);stage.rename(a.output)
    print('CAPTURED GEOGRAPHY AND FROZEN OFFLINE ASSESSMENT COMPLETE',flush=True)


if __name__=='__main__':main()
