"""Publish only a prospectively accepted review policy; keep the NN release fixed."""
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import re
import shutil
import sys
from common.bridge import sha256_file
from quality_estimation.event_runtime import event_runtime
from quality_estimation.support_aware_review import SupportAwareReview
from quality_estimation.experiment_scope import candidate_scope

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from scripts.experiments.visibility_cycle_20261130.freeze_policy import verify
from scripts.experiments.visibility_cycle_20261130.assess_frozen_policy import judge,conditional_benefit


def read(path):return json.loads(Path(path).read_text())
def save(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['freeze','assessment','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--runtime-version',default='gp-review-20261130-v2')
    a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}',a.runtime_version):raise ValueError('simple runtime version required')
    if a.output.exists():raise ValueError('preserve publication receipts')
    freeze=verify(a.freeze,ROOT);report=read(a.assessment)
    if (a.assessment.parent/'_SUCCESS').read_text().strip()!=sha256_file(a.assessment):raise ValueError('assessment did not finish cleanly')
    if report['source_freeze_sha256']!=sha256_file(a.freeze):raise ValueError('assessment belongs to another freeze')
    if report['source_sha256']!=freeze['source_sha256']['scripts/experiments/visibility_cycle_20261130/assess_frozen_policy.py']:
        raise ValueError('assessment implementation differs from the freeze')
    results=report['results'];random=report['random']['critical_recall_mean']
    decisions={name:judge(results[name],results['legacy'],random,freeze['confirmation_gates'])
               for name in freeze['candidates']if name!='legacy'}
    if decisions!=report['decisions']:raise ValueError('adoption metrics do not satisfy the recorded rules')
    if candidate_scope(freeze)!='online_if_validated':
        raise ValueError('offline-only or diagnostic-only experiments cannot update the online runtime')
    benefit=None
    if 'same_GP_global'in decisions:
        benefit=conditional_benefit(results['primary'],results['same_GP_global'],freeze['conditional_benefit_criteria'])
    selected=None
    if decisions['primary']['accepted']and(benefit is None or benefit):selected='primary'
    elif 'same_GP_global'in decisions and decisions['same_GP_global']['accepted']:selected='same_GP_global'
    if selected!=report['selected_candidate']or benefit!=report['conditional_benefit_over_same_GP_global']:
        raise ValueError('selected policy differs from the prospective fallback rule')
    if selected is None:
        save(a.output,dict(version='conditioned-policy-publication-1',published=False,current_pointer_unchanged=True,
            source_assessment_sha256=sha256_file(a.assessment),source_freeze_sha256=sha256_file(a.freeze),decisions=decisions))
        print('NO ACCEPTED CANDIDATE; PREVIOUS ONLINE RELEASE RETAINED',flush=True);return
    current_path=ROOT/'models/online/current.json';current=read(current_path)
    if current['perception_identity']!=freeze['perception_identity']:raise ValueError('current NN release changed; review before publication')
    chosen=freeze['candidates'][selected];source=Path(chosen['bundle'])
    review=SupportAwareReview(source,perception_identity=freeze['perception_identity'])
    relative='models/review/'+a.runtime_version;destination=ROOT/relative
    version_pointer=ROOT/'models/online'/(a.runtime_version+'.json')
    if destination.exists()or version_pointer.exists():raise ValueError('versioned runtime already exists')
    destination.mkdir(parents=True);shutil.copytree(source,destination/'primary')
    if sha256_file(destination/'primary/bundle_manifest.json')!=chosen['bundle_manifest_sha256']:
        raise ValueError('published candidate differs')
    shutil.copyfile(chosen['recording_policy'],destination/'recording_policy.json')
    audit=read(ROOT/current['exploration_policy'])
    audit.update(bundle_manifest_sha256=chosen['bundle_manifest_sha256'],created_utc=datetime.now(timezone.utc).isoformat(),
        source_previous_exploration_policy_sha256=sha256_file(ROOT/current['exploration_policy']),
        quality_GP_reused=True,GT_labels_observed_online=False,declares_perception_failure=False)
    save(destination/'exploration_policy.json',audit)
    condition=review.conditioning
    adoption=dict(version='published-context-policy-adoption-1',accepted=True,selected_frozen_candidate=selected,
        perception_identity=freeze['perception_identity'],neural_weights_changed=False,
        source_freeze_sha256=sha256_file(a.freeze),source_assessment_sha256=sha256_file(a.assessment),
        source_code_git=freeze['source_git'],gates=decisions[selected],
        independent_same_map_quality_roads=report['roads'],confirmation_rows=report['rows'],
        confirmation_conditions=report['conditions'],conditional_benefit_over_same_GP_global=benefit,
        environment_grouping=condition['grouping'],utility_weights=review.weights.tolist(),
        quality_columns=len(review.quality_columns),review_columns=len(review.error_columns),
        GP_training_target_definition_sha256=review.spec['review_target_definition_sha256'],
        calibration_normal_target_definition_sha256=condition['calibration_normal_target_definition_sha256'],
        metrics=results[selected],legacy_metrics=results['legacy'],random=report['random'],
        pointwise_rates_are_not_live_clip_rates=True,physical_visibility_GT_available=False,
        default_GT_audit_recording_enabled=False,automatic_training_admission=False,
        native_runtime_validation_recorded_separately=True)
    save(destination/'adoption.json',adoption)
    old_archive=ROOT/'models/online/history'/(current['runtime_version']+'.json');old_archive.parent.mkdir(exist_ok=True)
    if old_archive.exists():
        if old_archive.read_bytes()!=current_path.read_bytes():raise ValueError('old online history differs')
    else:shutil.copyfile(current_path,old_archive)
    catalog_path=ROOT/'models/catalog.json';catalog=read(catalog_path)
    previous_bundles={'primary':dict(path=catalog['reference_review_bundle'],bundle_manifest_sha256=catalog['review_bundle_manifest_sha256'])}
    previous_bundles.update({{'GP_only':'GP','RF_only':'RF'}.get(k,k):v for k,v in catalog.get('comparison_review_bundles',{}).items()})
    previous=dict(perception_release=catalog['perception_release'],review_bundles=previous_bundles)
    history=list(catalog.get('historical_runtimes',[]))
    if previous not in history:history.append(previous)
    catalog.update(reference_review_bundle=relative+'/primary',review_bundle_manifest_sha256=chosen['bundle_manifest_sha256'],
        reference_adoption=relative+'/adoption.json',historical_runtimes=history,comparison_review_bundles={},
        reference_status='Prospectively accepted GP review criteria on same-map held-out quality locations; unchanged NN, native checks separate.')
    save(catalog_path,catalog)
    pointer=dict(current,runtime_version=a.runtime_version,review_root=relative,
        event_policy=relative+'/recording_policy.json',exploration_policy=relative+'/exploration_policy.json',
        bundle_manifest_sha256=chosen['bundle_manifest_sha256'],
        recording_policy_sha256=sha256_file(destination/'recording_policy.json'),
        exploration_policy_sha256=sha256_file(destination/'exploration_policy.json'),
        source_adoption_decision_sha256=sha256_file(destination/'adoption.json'),
        previous_runtime_sha256=sha256_file(old_archive),operational_policy_revision=3)
    save(version_pointer,pointer);event_runtime(version_pointer,ROOT)
    save(current_path,pointer);event_runtime(current_path,ROOT)
    save(a.output,dict(version='conditioned-policy-publication-1',published=True,
        active_runtime=a.runtime_version,selected_candidate=selected,neural_weights_changed=False,
        bundle_manifest_sha256=chosen['bundle_manifest_sha256'],
        source_assessment_sha256=sha256_file(a.assessment),source_freeze_sha256=sha256_file(a.freeze),
        source_sha256=sha256_file(Path(__file__)),native_validation_pending=True))
    print('ACCEPTED GP POLICY PUBLISHED; UNCHANGED NN',a.runtime_version,flush=True)


if __name__=='__main__':main()
