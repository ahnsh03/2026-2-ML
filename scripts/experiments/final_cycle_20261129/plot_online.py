"""Plot a completed, version-bound observer session; no online GT is invented."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import math
import numpy as np
from common.bridge import sha256_file
from quality_estimation.event_recording import recording_priority
from quality_estimation.runtime_catalog import resolve_replay_runtime
from quality_estimation.shadow_artifacts import verify_outputs


def read(path):return json.loads(Path(path).read_text())
def lines(path):return [json.loads(line)for line in Path(path).read_text().splitlines()if line.strip()]


def load_timeline(session,repo):
    review=session/'review';archive=session/'archive'
    if not(archive/'receiver_done.json').exists():raise ValueError('stop the receiver before plotting')
    sealed=verify_outputs(review)
    run=read(review/'run.json');context=read(review/'context.json')
    if (run['status']!='complete' or (review/'_SUCCESS').read_text().strip()!=sha256_file(review/'run.json')
            or run['context_sha256']!=sha256_file(review/'context.json')):
        raise ValueError('completed observer provenance differs')
    runtime=resolve_replay_runtime(context,repo)
    bundle=repo/runtime['review_root']/'primary';manifest=read(bundle/'bundle_manifest.json')
    policy_path=bundle/'policy.json';policy=read(policy_path)
    if (sha256_file(bundle/'bundle_manifest.json')!=context['bundle_manifest_sha256']['primary']
            or manifest['artifact_sha256']['policy.json']!=sha256_file(policy_path)):
        raise ValueError('recorded review policy is no longer the pinned artifact')
    event=read(session/'event_policy.json')
    if (sha256_file(session/'event_policy.json')!=context['event_policy_sha256']
            or event!=context['event_policy']
            or event['perception_checkpoint_sha256']!=context['perception_identity']['checkpoint_sha256']
            or event['bundle_manifest_sha256']!=context['bundle_manifest_sha256']['primary']):
        raise ValueError('recording policy belongs to another session/model')
    sources=lines(review/'processed_rgb.jsonl');predictions=lines(review/'predictions.jsonl')
    ids=[row['sample_id']for row in sources]
    if not ids or len(set(ids))!=len(ids) or ids!=[row['sample_id']for row in predictions] or len(ids)!=run['processed']:
        raise ValueError('source/prediction population differs')
    t=np.asarray([row['receiver_elapsed_seconds']for row in sources],float)
    if not np.isfinite(t).all()or np.any(np.diff(t)<=0):raise ValueError('receiver clock must be finite and increasing')
    primary=[];priority=[];latency=[]
    for source,row in zip(sources,predictions):
        if (row['perception_identity']!=context['perception_identity']
                or row['rgb_sha256']!=source['expected_sha256']['rgb']
                or row['uses_ground_truth']is not False or row['admission_approved']is not False):
            raise ValueError('prediction identity, source pixels or admission state differs')
        values=row['review']['primary'];primary.append(values)
        priority.append(recording_priority(values,policy))
        latency.append((datetime.fromisoformat(row['processed_utc'])-datetime.fromisoformat(source['received_utc'])).total_seconds())
    quality=np.array([row['estimated_iou']for row in primary])
    lower=np.array([row['interval90_lower']for row in primary]);upper=np.array([row['interval90_upper']for row in primary])
    if (not all(np.isfinite(value).all()for value in [quality,lower,upper,priority,latency])
            or np.any(lower>upper)or np.any(quality<0)or np.any(quality>1)):
        raise ValueError('invalid plotted estimate/interval')
    at={key:i for i,key in enumerate(ids)};events=[]
    path=review/'triggers.jsonl'
    for event_row in lines(path)if path.exists()else[]:
        if(event_row['sample_id']not in at or event_row['context']['bundle_manifest_sha256']!=context['bundle_manifest_sha256']['primary']
                or event_row['context']['perception_checkpoint_sha256']!=context['perception_identity']['checkpoint_sha256']
                or event_row['uses_ground_truth']is not False):
            raise ValueError('trigger is not associated with this scored population')
        i=at[event_row['sample_id']]
        if not math.isclose(event_row['score'],priority[i],rel_tol=0,abs_tol=1e-10):
            raise ValueError('trigger score differs from the frozen pointwise priority')
        events.append(i)
    return dict(t=t,quality=quality,lower=lower,upper=upper,priority=np.asarray(priority),
        events=np.asarray(events,int),context=context,entry_score=event['entry_score'],
        receiver_to_score_p95_seconds=float(np.quantile(latency,.95)),
        controlled_fixture=bool(event.get('test_only')),ids=ids,output_artifacts_sealed=sealed,
        consecutive_frames=event['consecutive_frames'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[3]);args=parser.parse_args()
    if args.output.exists():raise ValueError('preserve an existing online figure')
    data=load_timeline(args.session,args.repo)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(16,9),layout='constrained',sharex=True)
    axes[0].plot(data['t'],data['quality'],color='#5368b6',label='Estimated whole-frame lane IoU')
    axes[0].fill_between(data['t'],data['lower'],data['upper'],color='#5368b6',alpha=.16,label='Calibrated 90% interval')
    axes[0].set(ylabel='Estimated IoU (not online GT)',ylim=(0,1.05));axes[0].legend(loc='best')
    axes[1].plot(data['t'],data['priority'],color='#178282',label='Frozen pointwise recording priority')
    axes[1].axhline(data['entry_score'],color='#bb8857',ls='--',label='Separate Cal recording cutoff')
    for ax in axes:
        for k,index in enumerate(data['events']):
            ax.axvline(data['t'][index],color='#b65050',alpha=.5,label='Trigger-associated source frame'if k==0 else None)
        ax.spines[['top','right']].set_visible(False)
        ax.tick_params(labelsize=13)
    axes[1].set(ylabel='Weighted review priority (not a probability)',xlabel='Receiver elapsed seconds (not camera exposure UTC)')
    axes[1].legend(loc='best');fig.suptitle(('CONTROLLED FIXTURE: 'if data['controlled_fixture']else'Actual observer: ')+
        'online estimates and recording requests',fontsize=21)
    fig.supxlabel(str(data['consecutive_frames'])+'-frame/cooldown gate, original-JPEG clips; no GT accuracy or physical-failure claim from this timeline.',fontsize=13)
    args.output.mkdir(parents=True);files={}
    for extension in ['png','svg']:
        path=args.output/('online_timeline.'+extension);fig.savefig(path,dpi=100);files[path.name]=sha256_file(path)
    plt.close(fig)
    inputs=[args.session/name for name in ['review/context.json','review/run.json','review/predictions.jsonl','review/processed_rgb.jsonl','event_policy.json']]
    (args.output/'timeline.json').write_text(json.dumps(dict(
        source_sha256=sha256_file(Path(__file__)),input_sha256={str(path.relative_to(args.session)):sha256_file(path)for path in inputs},
        figures_sha256=files,perception_identity=data['context']['perception_identity'],
        bundle_manifest_sha256=data['context']['bundle_manifest_sha256']['primary'],scored_rows=len(data['ids']),triggers=len(data['events']),
        receiver_to_score_p95_seconds=data['receiver_to_score_p95_seconds'],controlled_fixture=data['controlled_fixture'],
        output_artifacts_sealed=data['output_artifacts_sealed'],
        scope='Predictions paired to exact processed RGB IDs and policy, not GT performance. Vertical markers use the associated source receive time; trigger creation/inference occurs later.'),indent=2,allow_nan=False)+'\n')
    print('VERSION-BOUND ONLINE TIMELINE',len(data['ids']),len(data['events']),flush=True)


if __name__=='__main__':main()
