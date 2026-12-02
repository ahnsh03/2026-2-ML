"""Export reviewed aggregates only; raw membership, paths and optimizer stay private."""
import argparse,hashlib,json,re,shutil
from datetime import datetime,timezone
from pathlib import Path


def copy_files(source, destination):
    """Copy bytes without requiring ownership/permission support on asset volumes."""
    destination.mkdir(parents=True, exist_ok=False)
    for path in source.rglob('*'):
        target = destination / path.relative_to(source)
        if path.is_symlink():
            raise ValueError('Evidence export requires ordinary files')
        if path.is_dir():
            target.mkdir(exist_ok=False)
        elif path.is_file():
            shutil.copyfile(path, target)
            if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(target.read_bytes()).digest():
                raise ValueError('Copied bytes differ')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--rendered',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();p,o=a.study,a.output
    if o.exists():raise ValueError('Preserve previous exports')
    read=lambda f:json.loads(f.read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    forbidden=re.compile(r'/(?:mnt|home|Users)/|[A-Z]:[\\/]|\b20\d{6}_\d{6}_')
    o.mkdir(parents=True);(o/'reports').mkdir()
    def public_labels(value):
        if isinstance(value,dict):
            return {key:({f'legacy_group_{i+1:02d}':v for i,(_,v)in enumerate(sorted(item.items()))}
                         if key=='supported_by_road'else public_labels(item))for key,item in value.items()}
        if isinstance(value,list):return [public_labels(item)for item in value]
        return value
    def save(name,obj):
        text=json.dumps(public_labels(obj),indent=2,allow_nan=False)+'\n'
        if forbidden.search(text):raise ValueError('Private identifier in '+name)
        (o/name).write_text(text)
    sources={}
    reports={
        'historical_r1_claim_audit.json':'reports/historical_r1_claim_source_audit_v2.json',
        'confirmation_RGB_QA.json':'reports/confirmation_RGB_technical_audit_v2.json',
        'fixed_pose_GT_stability.json':'reports/fixed_pose_GT_stability_v1.json',
        'original_train_membership.json':'reports/original_train_membership_check_v2.json',
        'rare_RGB_admissions.json':'rare_condition/protocol/admission_seal_v1.json',
        'scientific_source_recheck.json':'reports/source_freezes_recheck_final_v1.json',
        'completed_training_ledger.json':'reports/completed_training_ledger_v1.json',
        'r3_prefix_equivalence.json':'r3_quality_objective/reports/prefix_equivalence_v1.json',
        'r3_Dev_repeat_decision.json':'r3_quality_objective/protocol/Dev_repeat_decision_sealed_v1.json',
        'opened_moving_plan.json':'rare_opened_moving/protocol/plan_v2.json',
        'opened_moving_training_overlap.json':'rare_opened_moving/reports/training_overlap_audit_v2.json',
        'primary.json':'reports/fresh_assessment_complete_v1.json',
        'weak_weather_secondary.json':'reports/weak_weather_secondary_complete_v1.json',
        'frozen_original_GP_quality.json':'reports/fresh_original_GP_quality_v1.json',
        'rare_condition.json':'rare_condition/reports/comparison_complete_v1.json',
        'spatial_confirmation.json':'spatial_confirmation/reports/comparison_complete_v1.json',
        'r3_quality_objective.json':'r3_quality_objective/reports/comparison_complete_v1.json',
        'headroom_coverage_pilot.json':'headroom_coverage/reports/comparison_complete_v1.json',
        'opened_moving_transfer.json':'rare_opened_moving/reports/comparison_complete_v1.json',
        'opened_moving_not_executed.json':'rare_opened_moving/reports/not_executed_v1.json',
        'headroom_not_executed.json':'headroom_coverage/reports/not_executed_v1.json'}
    for name,file in reports.items():
        f=p/file
        if f.exists():save('reports/'+name,read(f));sources[file]=sha(f)
    if not(o/'reports/primary.json').exists():raise ValueError('Completed primary report required, not a progress snapshot')
    choice=read(p/'protocol/Dev_choice_sealed_v1.json')
    save('reports/development_selection.json',dict(utc=choice['utc'],selected=choice['selected'],
        all_choices=choice['all_choices'],confirmation_outcomes_opened=choice['confirmation_outcomes_opened'],
        initial=[dict(arm=r['arm'],budget=r['budget'],replicate=r['replicate'],seed=r['seed'],
            condition_IoU=r['development']['primary_condition_macro_IoU'],all_cells_supported=r['development']['all_planned_site_cells_supported'],by_weather=r['development']['by_weather'],by_hour=r['development']['by_hour'])for r in choice['initial_factorial']],
        source_sha256=sha(p/'protocol/Dev_choice_sealed_v1.json')))
    intent=read(p/'protocol/study_intent_v1.json');keys=['version','created_utc','deadline_utc','parent','parent_checkpoint_sha256','candidate_rows','replay_rows','budgets','selection_arms','first_training_seed','selection_seed','input_transform','source_pool','GP_selection','environment','training','development','confirmation','repeats','deployment','numeric_integrity','source_sha256']
    scientific={k:intent[k]for k in keys};scientific['original_plan_not_final_execution']=True
    scientific['actual_execution']=read(p/'protocol/Dev_futility_decision_v1.json')
    amendment=read(p/'protocol/futility_amendment_v2.json');scientific['prospective_amendment']={k:amendment[k]for k in ['version','utc','reason','timing','rule','consequences','replaces_only','original_training_freeze_sha256','prelaunch_draft_sha256','prelaunch_revision','source_sha256']}
    scientific['source_commits']=dict(factorial='cc7d845b04332b58aa05f73d2addc418a7ba10b9',r3_prefix='e1e89878851bf78794f5f6f53665884c279eb1af',headroom='7a5195f')
    scientific['label_budget']=read(p/'protocol/label_budget_accounting_v1.json')
    save('reports/protocol_and_execution.json',scientific)
    # Whitelist scalar scientific receipts; original train_parent_groups contain
    # private capture names and must never be recursively copied.
    receipts=[];recipes=[]
    recipe_fields=['schema_version','selection_arms','seed','steps','new_per_batch','replay_per_batch','batch_size','learning_rate','learning_rate_horizon_steps','minimum_lr_factor','warmup_steps','weight_decay','gradient_clip_norm','precision','loss_precision','workers','checkpoint_every','replay_distillation_weight','distillation_temperature','augmentation','normalization','loss_kwargs','export_checkpoints_at','source_parent','parent_checkpoint_sha256','scope']
    recipe_fields += ['parent_perception_identity','cumulative_replay_rows','new_rows','original_replay_rows','previous_admitted_replay_rows','source_git','source_implementation_sha256','selection_protocol_sha256','development_selection_steps']
    roots=[('v6',p/'runs'),('rare_stress',p/'rare_condition/runs'),('r3_objective',p/'r3_quality_objective/runs'),('headroom',p/'headroom_coverage/runs')]
    fields=['schema_version','status','created_utc','arm','seed','initial_checkpoint_sha256','target_policy_sha256','new_rows','replacement_replay_rows','replay_rows','steps','protocol_sha256','source_sha256','final_test_accessed','strict_bitwise_determinism','precision','allowed_nondeterministic_operations','export_checkpoints_at','runtime_hardware','elapsed_seconds','new_draws','replay_draws','first_loss','last_loss','checkpoint_sha256','batch_norm_buffers_unchanged']
    for family,root in roots:
        for f in sorted(root.glob('*/summary.json')):
            r=read(f)
            protocol=f.parent/'protocol.json'
            if protocol.exists():
                raw=read(protocol);recipes.append(dict(study=family,name=f.parent.name,executed=True,raw_protocol_sha256=sha(protocol),parameters={k:raw[k]for k in recipe_fields if k in raw}))
            receipts.append(dict(study=family,name=f.parent.name,**{k:r[k]for k in fields if k in r}));sources[str(f.relative_to(p))]=sha(f)
    save('reports/training_receipts.json',dict(models=receipts,scope='Available rows, actual draws, optimizer steps and source execution are distinct; no raw membership or optimizer included.'))
    save('reports/executed_training_recipes.json',dict(models=recipes,scope='Executed new runs only, scientific protocol fields whitelisted. Reused historical r3 uniform control is its old10k snapshot from30k source execution; see the preserved prior study, not a new10k source job.'))
    for name,source in [('figures',a.rendered/'figures'),('tables',a.rendered/'tables')]:
        copy_files(source,o/name)
    save('reports/figure_export.json',read(a.rendered/'export_receipt.json'))
    cases=p/'figures/fixed_cases_v1'
    if not(cases/'frame_index.json').exists():raise ValueError('Verified fixed GT layers required')
    index=read(cases/'frame_index.json');assert index['primary_counts_exact']and index['images']==96
    copy_files(cases,o/'cases')
    rare_cases=p/'figures/rare_fixed_cases_v1'
    if (rare_cases/'frame_index.json').exists():
        rare_index=read(rare_cases/'frame_index.json');assert rare_index['primary_counts_exact'] and rare_index['images']==96
        copy_files(rare_cases,o/'rare_cases')
    rare_contacts=p/'figures/rare_fixed_case_contacts_v1'
    if rare_contacts.exists():copy_files(rare_contacts,o/'rare_case_contacts')
    contacts=p/'figures/fixed_case_contacts_v2'
    if contacts.exists():copy_files(contacts,o/'case_contacts')
    for folder in ['figures','tables','cases','case_contacts','rare_cases','rare_case_contacts']:
        root=o/folder
        if not root.exists():continue
        for f in root.rglob('*'):
            if f.is_file()and f.suffix in ['.json','.csv','.svg']and forbidden.search(f.read_text()):raise ValueError('Private text in '+str(f.relative_to(o)))
    save('reports/source_report_hashes.json',sources)
    save('export.json',dict(version='early-stage-reviewed-aggregate-export-1',utc=datetime.now(timezone.utc).isoformat(),
        exporter_sha256=sha(Path(__file__)),primary_report_sha256=sha(p/'reports/fresh_assessment_complete_v1.json'),raw_datasets_included=False,
        full_memberships_included=False,optimizer_included=False,current_runtime_changed=False,website_edited=False,
        legacy_capture_names_anonymized=True,legacy_alias_scope='Sorted original validation route names, same cohort across models; numerical per-route metrics unchanged. Raw names and original report hashes remain in the external source ledger.',
        scope='All declared completed comparisons and negative outcomes retained. Additional original-model/mature-model studies are not one common training regime. Shared new432-frame grid, no independent-city or human-visibility claim.'))
    print(json.dumps(dict(output_files=sum(f.is_file()for f in o.rglob('*')),training_receipts=len(receipts))),flush=True)


if __name__=='__main__':main()
