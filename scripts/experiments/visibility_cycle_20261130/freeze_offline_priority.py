"""Freeze a separate offline-priority experiment before any fresh outcomes."""
from pathlib import Path
from datetime import datetime, timezone
import argparse,json,subprocess
from common.bridge import sha256_file
from quality_estimation.offline_priority import OfflineReviewPriority
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.review_target_registry import target_definition
from quality_estimation.visibility_targets import visibility_definition_sha256


def read(path):return json.loads(Path(path).read_text())


def load(entry,repo):
    if entry['kind']=='offline_priority':return OfflineReviewPriority(entry['bundle'],repo)
    if entry['kind']=='legacy':return SupportAwareReview(entry['bundle'])
    raise ValueError('unknown offline priority experiment model')


def verify(path,repo):
    spec=read(path);repo=Path(repo).resolve()
    if (spec['version']!='offline-priority-freeze-1'or spec['candidate_use']!='offline_only'or
            spec['online_adoption_eligible']is not False):raise ValueError('offline-only freeze required')
    if visibility_definition_sha256(target_definition(spec['primary_target']))!=spec['target_definition_sha256']:
        raise ValueError('frozen review target changed')
    for filename,digest in spec['artifact_sha256'].items():
        if sha256_file(Path(filename))!=digest:raise ValueError('frozen artifact changed: '+filename)
    for relative,digest in spec['source_sha256'].items():
        source=(repo/relative).resolve();source.relative_to(repo)
        if sha256_file(source)!=digest:raise ValueError('frozen source changed: '+relative)
    for entry in spec['candidates'].values():
        model=load(entry,repo)
        if model.identity!=spec['perception_identity']or sha256_file(model.root/'bundle_manifest.json')!=entry['bundle_manifest_sha256']:
            raise ValueError('frozen candidate identity differs')
    return spec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--verify',type=Path);p.add_argument('--recipe',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();repo=a.repo.resolve()
    if a.verify:
        if a.recipe or a.output:raise ValueError('choose new freeze or verification')
        spec=verify(a.verify,repo);print('OFFLINE PRIORITY FREEZE VERIFIED',spec['frozen_utc'],flush=True);return
    if not a.recipe or not a.output:p.error('--recipe and --output required')
    if a.output.exists():raise ValueError('never overwrite a prospective freeze')
    recipe=read(a.recipe)
    if set(recipe['candidates'])!={'primary','same_GP_global','legacy'}:raise ValueError('explicit fixed comparison required')
    if recipe['candidate_use']!='offline_only':raise ValueError('no online activation from this experiment')
    if subprocess.check_output(['git','-C',str(repo),'status','--porcelain','--','src','scripts','config','tests'],text=True).strip():
        raise ValueError('commit scientific source before the fresh confirmation')
    confirmation=Path(recipe['confirmation_root'])
    if any(confirmation.rglob('*_Intensity.png'))or any(confirmation.rglob('_SUCCESS')):
        raise ValueError('confirmation root already contains outcomes')
    models={k:load(v,repo)for k,v in recipe['candidates'].items()};identity=models['legacy'].identity
    if any(m.identity!=identity for m in models.values()):raise ValueError('perception must remain fixed')
    source={}
    for name in ['src/quality_estimation','src/camera_semantic_perception','src/common','scripts/experiments/visibility_cycle_20261130']:
        source.update({str(f.relative_to(repo)):sha256_file(f)for f in(repo/name).rglob('*.py')})
    for name in ['scripts/experiments/roi9_drive_20261126/collect.py','scripts/experiments/roi9_gp_20261125/extract.py','scripts/experiments/environment_cycle_20261127/environment_features.py']:
        source[name]=sha256_file(repo/name)
    files=[a.recipe,Path(recipe['protocol']),Path(recipe['inputs']),*[Path(v)for v in recipe['plans']],
           *[Path(v)for v in recipe['additional_artifacts']],*[Path(v)for v in recipe['excluded_packs']]]
    candidates={}
    for key,model in models.items():
        for file in model.root.rglob('*'):
            if file.is_file():files.append(file)
        if isinstance(model,OfflineReviewPriority):
            for file in model.base.root.rglob('*'):
                if file.is_file():files.append(file)
            files.append(repo/model.spec['base_event_policy_repository_path'])
        candidates[key]=dict(recipe['candidates'][key],bundle=str(model.root),bundle_manifest_sha256=sha256_file(model.root/'bundle_manifest.json'))
    files.append(Path(read(recipe['inputs'])['schema']))
    spec=dict(recipe,version='offline-priority-freeze-1',frozen_utc=datetime.now(timezone.utc).isoformat(),
        source_git=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
        perception_identity=identity,candidates=candidates,source_sha256=dict(sorted(source.items())),
        artifact_sha256={str(f.resolve()):sha256_file(f)for f in files},
        balanced_gates=read(recipe['protocol'])['balanced_gates'],
        conditional_criteria=read(recipe['protocol'])['conditional_criteria'],
        target_definition_sha256=visibility_definition_sha256(target_definition(recipe['primary_target'])),
        online_adoption_eligible=False,uses_online_ground_truth=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(spec,indent=2,allow_nan=False)+'\n')
    verify(a.output,repo);print('NEW OFFLINE PRIORITY FREEZE VERIFIED',spec['frozen_utc'],flush=True)


if __name__=='__main__':main()
