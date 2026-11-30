"""Publish only a confirmed offline-priority bundle; never changes online state."""
from pathlib import Path
import argparse,json,shutil
from common.bridge import sha256_file
from quality_estimation.offline_priority import OfflineReviewPriority
from scripts.experiments.visibility_cycle_20261130.freeze_offline_priority import verify


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['freeze','assessment','RGB-parity','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3]);a=p.parse_args();repo=a.repo.resolve()
    destination=a.output.resolve();destination.relative_to(repo/'models/review')
    if destination.exists():raise ValueError('never overwrite an offline release')
    frozen=verify(a.freeze,repo);path=a.assessment/'summary.json';report=json.loads(path.read_text())
    if ((a.assessment/'_SUCCESS').read_text().strip()!=sha256_file(path)or
        report['version']!='frozen-offline-priority-assessment-1'or
        report['source_freeze_sha256']!=sha256_file(a.freeze)or report['online_candidate_accepted']is not False):
        raise ValueError('completed, bound offline assessment required')
    geography=a.assessment/'geography.json'
    if(report.get('quality_location_geography_passed')is not True or not geography.exists()or
       report.get('source_geography_assessment_sha256')!=sha256_file(geography)or
       json.loads(geography.read_text())['passed']is not True):
        raise ValueError('complete actual-position separation evidence required')
    selected=report['selected_offline_candidate']
    if selected not in ['primary','same_GP_global']or report['offline_decisions'][selected]['accepted']is not True:
        raise ValueError('no offline candidate passed the prospective confirmation')
    parity=json.loads(a.RGB_parity.read_text())
    required=['RGB_pixel_SHA_equal','NN_bits_equal','summary69_equal','environment408_equal',
              'component26_equal','both_fixed_budget_selections_equal']
    if (not all(parity[k]is True for k in required)or parity['source_assessment_sha256']!=sha256_file(path)
        or parity['source_freeze_sha256']!=sha256_file(a.freeze)or parity['rows']!=report['rows']):
        raise ValueError('raw-RGB execution must reproduce all frozen decisions')
    entry=frozen['candidates'][selected];model=OfflineReviewPriority(entry['bundle'],repo)
    if entry['bundle_manifest_sha256']!=report['candidate_bundle_manifests'][selected]:
        raise ValueError('confirmation model differs from publication input')
    files=['bundle_manifest.json',*model.spec['artifact_sha256']]
    destination.mkdir(parents=True)
    for name in files:
        source=model.root/name;target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        if sha256_file(source)!=sha256_file(target):raise ValueError('offline artifact copy changed')
    acceptance=dict(version='offline-priority-acceptance-1',accepted=True,online_eligible=False,
        selected_candidate=selected,perception_identity=model.identity,
        bundle_manifest_sha256=sha256_file(destination/'bundle_manifest.json'),
        source_freeze_sha256=sha256_file(a.freeze),source_assessment_sha256=sha256_file(path),
        source_RGB_parity_sha256=sha256_file(a.RGB_parity),source_frozen_git=frozen['source_git'],
        prospective_gates=frozen['balanced_gates'],decision=report['offline_decisions'][selected],
        metrics=report['results'][selected]['fixed_budget'],
        conditional_benefit_over_same_GP_global=report['offline_conditional_benefit_over_same_GP_global'],
        uses_GT_for_inference=False,uses_SDK_for_inference=False,automatic_training_admission=False,
        publication_source_sha256=sha256_file(Path(__file__)),
        scope='Same-map held-out quality-location offline review queue only. Engineering visibility proxy, not human visibility truth. No recording threshold or retraining-improvement claim.')
    (destination/'offline_acceptance.json').write_text(json.dumps(acceptance,indent=2,allow_nan=False)+'\n')
    OfflineReviewPriority(destination,repo);verify(a.freeze,repo)
    (destination/'_SUCCESS').write_text(sha256_file(destination/'bundle_manifest.json')+'\n')
    print('PUBLISHED VERIFIED OFFLINE PRIORITY; ONLINE POINTER UNCHANGED',flush=True)


if __name__=='__main__':main()
