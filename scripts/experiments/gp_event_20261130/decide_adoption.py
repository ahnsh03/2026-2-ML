"""Apply prospective GP-only adoption and its predeclared parent fallback."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys

repo=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(repo))
from common.bridge import sha256_file
from scripts.experiments.gp_event_20261130.assess_review import judge


def read(path):
    return json.loads(Path(path).read_text())


def choose(freeze,neural,review):
    results=review['results']
    for name in [freeze['primary_review_name'],freeze['parent_review_name']]:
        result=results[name]
        if result['quality_kind']!='GP'or result['error_kind']!='GP':
            raise ValueError('primary/fallback must both use GP')
        computed=judge(result['supported_quality_road_macro_MAE'],
            result['supported_interval90_road_macro_coverage'],result['review']['utility_recall'],
            result['random100_mean']['utility_recall'],
            {road:v['rows']for road,v in result['whole_quality_supported_by_road'].items()},freeze['gates'])
        if result['gates']!=computed:raise ValueError('reported GP gates differ from the frozen criteria')
    selected=freeze['perception_models']['selected']['perception_identity']
    parent=freeze['perception_models']['parent_r2']['perception_identity']
    changed=selected!=parent
    neural_accepted=changed and neural['passes']
    primary=freeze['primary_review_name'];fallback=freeze['parent_review_name']
    if results[primary]['gates']['passes']and(neural_accepted or not changed):
        name=primary;reason='Dev-chosen GP pair passed prospective confirmation'
    elif results[fallback]['gates']['passes']:
        name=fallback;reason='Retain the prospectively declared parent GP; the selected new pair did not pass all gates'
    else:
        name=None;reason='Neither declared GP pair passed; no new online pointer may be published'
    candidate=next(v for v in freeze['review_candidates']if v['name']==name)if name else None
    return dict(neural_development_release_accepted=neural_accepted,
        new_online_pipeline_accepted=name is not None,online_review_name=name,
        online_perception_identity=candidate['perception_identity']if candidate else None,
        online_bundle=candidate['bundle']if candidate else None,
        online_bundle_manifest_sha256=candidate['bundle_manifest_sha256']if candidate else None,
        parent_GP_fallback_accepted=results[fallback]['gates']['passes'],
        GP_default_is_user_directed=True,RF_is_diagnostic_only=True,
        no_post_confirmation_checkpoint_or_family_substitution=True,reason=reason)


def validate(freeze_path,neural_path,review_path):
    freeze,neural,review=read(freeze_path),read(neural_path),read(review_path)
    digest=sha256_file(freeze_path)
    if (neural['source_freeze_sha256']!=digest or review['source_freeze_sha256']!=digest
            or neural['source_index_sha256']!=review['source_index_sha256']
            or review.get('role')!='confirmation'or review.get('selection_before_GT')is not True
            or review.get('no_post_confirmation_retuning')is not True):
        raise ValueError('confirmation reports do not share the frozen data/model decision')
    if review_path.with_name('_SUCCESS').read_text().strip()!=sha256_file(review_path):
        raise ValueError('review confirmation is incomplete')
    for path,expected in freeze['artifact_sha256'].items():
        if sha256_file(Path(path))!=expected:raise ValueError('frozen artifact changed: '+Path(path).name)
    for name,expected in freeze['implementation_sha256'].items():
        if sha256_file(repo/name)!=expected:raise ValueError('restore frozen assessment code: '+name)
    return freeze,neural,review


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['freeze','neural','review','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError('preserve the adoption decision')
    freeze,neural,review=validate(a.freeze,a.neural,a.review)
    result=dict(version='GP-event-adoption-decision-1',decided_utc=datetime.now(timezone.utc).isoformat(),
        **choose(freeze,neural,review),source_freeze_sha256=sha256_file(a.freeze),
        source_neural_sha256=sha256_file(a.neural),source_review_sha256=sha256_file(a.review),
        source_sha256=sha256_file(Path(__file__)),
        scope='Fresh same-map offline adoption. Native event-only monitoring, 50-series replay, physical human-wheel tests and40-series hardware are separate validation scopes.')
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('GP ADOPTION',result['online_review_name'],result['reason'],flush=True)


if __name__=='__main__':main()
