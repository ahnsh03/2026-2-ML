"""Freeze explicit review candidates and source before new Capture Mode confirmation."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import subprocess
from common.bridge import sha256_file
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.experiment_scope import candidate_scope
from quality_estimation.review_target_registry import target_definition
from quality_estimation.visibility_targets import visibility_definition_sha256
from quality_estimation.component_review import load_frozen_review


def read(path):return json.loads(Path(path).read_text())


def verify(path, repo):
    spec=read(path);root=Path(repo).resolve()
    if spec['version']!='visibility-policy-freeze-1':raise ValueError('unknown policy freeze')
    scope=candidate_scope(spec)
    definition=target_definition(spec.get('primary_target','stats_r1'))
    if 'primary_target_definition_sha256'in spec and spec['primary_target_definition_sha256']!=visibility_definition_sha256(definition):
        raise ValueError('frozen primary target definition changed')
    for file,digest in spec['artifact_sha256'].items():
        if sha256_file(Path(file))!=digest:raise ValueError('frozen experiment artifact changed: '+file)
    for relative,digest in spec['source_sha256'].items():
        file=(root/relative).resolve();file.relative_to(root)
        if sha256_file(file)!=digest:raise ValueError('frozen source changed: '+relative)
    for entry in spec['candidates'].values():
        model=load_frozen_review(entry,scope=scope,perception_identity=spec['perception_identity'])
        if sha256_file(model.root/'bundle_manifest.json')!=entry['bundle_manifest_sha256']:
            raise ValueError('frozen candidate bundle changed')
        policy=read(entry['recording_policy'])
        if (policy['bundle_manifest_sha256']!=entry['bundle_manifest_sha256']or
            policy['review_policy_sha256']!=sha256_file(model.root/'policy.json')or
            policy.get('uses_online_ground_truth')is not False):
            raise ValueError('recording policy is not bound to this frozen candidate')
    return spec


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3])
    p.add_argument('--verify',type=Path)
    p.add_argument('--recipe',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args();root=a.repo.resolve()
    if a.verify:
        if a.recipe or a.output:raise ValueError('choose verification or a new freeze')
        d=verify(a.verify,root);print('FREEZE VERIFIED',d['frozen_utc'],flush=True);return
    if not a.recipe or not a.output:p.error('new freezes require --recipe and --output')
    if a.output.exists():raise ValueError('never rewrite a protocol freeze')
    recipe=read(a.recipe)
    scope=candidate_scope(recipe)
    dirty=subprocess.check_output(['git','-C',str(root),'status','--porcelain','--','src','scripts','config'],text=True)
    if dirty.strip():raise ValueError('commit the scientific/runtime source before confirmation')
    confirmation=Path(recipe['confirmation_root'])
    if any(confirmation.glob('**/*_Intensity.png')) or any(confirmation.glob('**/_SUCCESS')):
        raise ValueError('fresh confirmation root already contains captured data')
    if set(recipe['candidates']) not in [{'primary','legacy'},{'primary','same_GP_global','legacy'}]:
        raise ValueError('explicit primary and legacy, with at most one predeclared global fallback')
    models={name:load_frozen_review(entry,scope=scope)for name,entry in recipe['candidates'].items()}
    identity=models['legacy'].identity
    if any(model.identity!=identity for model in models.values()):raise ValueError('NN must remain fixed')
    sources={}
    for directory in ['src/quality_estimation','src/camera_semantic_perception','src/common',
                      'scripts/experiments/visibility_cycle_20261130']:
        sources.update({str(f.relative_to(root)):sha256_file(f)for f in(root/directory).rglob('*.py')})
    for relative in ['scripts/experiments/roi9_drive_20261126/collect.py',
                     'scripts/experiments/roi9_gp_20261125/extract.py',
                     'scripts/experiments/environment_cycle_20261127/environment_features.py']:
        sources[relative]=sha256_file(root/relative)
    artifacts={}
    candidates={}
    for name,entry in recipe['candidates'].items():
        model=models[name]
        manifest=model.root/'bundle_manifest.json'
        for file in [manifest,model.root/'_SUCCESS',*[model.root/n for n in model.spec['artifact_sha256']]]:
            if file.exists():artifacts[str(file.resolve())]=sha256_file(file)
        policy_path=Path(entry['recording_policy']).resolve();artifacts[str(policy_path)]=sha256_file(policy_path)
        candidates[name]=dict(entry,bundle=str(model.root),recording_policy=str(policy_path),
            bundle_manifest_sha256=sha256_file(manifest))
    inputs=read(recipe['inputs']);protocol=read(recipe['protocol'])
    for entry in inputs['datasets'].values():
        for field in ['pack','dense','environment']:
            file=Path(entry[field]).resolve();artifacts[str(file)]=sha256_file(file)
            if file.with_suffix('.json').exists():artifacts[str(file.with_suffix('.json'))]=sha256_file(file.with_suffix('.json'))
    for file in [a.recipe,Path(recipe['inputs']),Path(recipe['comparison'])/'summary.json',
                 Path(recipe['comparison'])/'policies.json',Path(recipe['choice']),Path(recipe['protocol']),
                 Path(inputs['schema']),*[Path(f)for f in recipe['plans']],
                 *[Path(f)for f in recipe.get('additional_artifacts',[])]]:
        file=file.resolve();artifacts[str(file)]=sha256_file(file)
    target_recipe=recipe.get('primary_target',inputs.get('target_recipe','stats_r1'))
    if target_recipe!=inputs.get('target_recipe','stats_r1'):raise ValueError('freeze and comparison targets differ')
    definition=target_definition(target_recipe)
    frozen=dict(recipe,version='visibility-policy-freeze-1',frozen_utc=datetime.now(timezone.utc).isoformat(),
        candidate_use=scope,
        source_git=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
        perception_identity=identity,candidates=candidates,source_sha256=dict(sorted(sources.items())),
        artifact_sha256=dict(sorted(artifacts.items())),confirmation_gates=protocol['confirmation_gates'],
        offline_gates=protocol.get('offline_gates'),
        offline_conditional_benefit_criteria=protocol.get('offline_conditional_benefit_criteria'),
        primary_target=target_recipe,primary_target_definition_sha256=visibility_definition_sha256(definition),
        uses_online_ground_truth=False,
        scope='Prospective same-map quality-location confirmation; old opened data are regression only. No neural-training geographic independence claim.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(frozen,indent=2,allow_nan=False)+'\n')
    verify(a.output,root);print('NEW FREEZE VERIFIED',frozen['frozen_utc'],flush=True)


if __name__=='__main__':main()
