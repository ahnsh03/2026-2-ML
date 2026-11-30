"""Choose untouched map segments using geometry only, with complete references."""
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import argparse,json,math
import numpy as np
from common.bridge import sha256_file
from quality_estimation.confirmation_geography import references,point_to_polylines,validate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--map-root',type=Path,required=True);p.add_argument('--geography',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--length-m',type=float,default=64.)
    p.add_argument('--seed',type=int,default=301210)
    a=p.parse_args()
    if a.output.exists()or not 32<=a.length_m<=64:raise ValueError('new bounded geometry-only plan required')
    geo,tree,prior,_=references(a.geography);limits=geo['planned_limits']
    links=[r for r in json.loads((a.map_root/'link_set.json').read_text())if not r['lazy_init']and not r['opp_traffic']]
    nodes={r['idx']:r for r in json.loads((a.map_root/'node_set.json').read_text())}
    byfrom=defaultdict(list);byto=defaultdict(list)
    for link in links:byfrom[link['from_node_idx']].append(link);byto[link['to_node_idx']].append(link)
    candidates={'junction':[],'main':[]}
    def candidate(points,start,end,metadata):
        p=np.asarray(points,float);stations=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1))]
        if start<1 or end>stations[-1]-1:return
        x=np.linspace(start,end,math.ceil(end-start)+1)
        pts=np.column_stack([np.interp(x,stations,p[:,j])for j in range(3)])
        turn=float(np.ptp(np.unwrap(np.arctan2(np.diff(pts[:,1]),np.diff(pts[:,0])))))
        if turn>.6 or np.ptp(pts[:,2])>2:return
        historical=float(tree.query(pts[:,:2])[0].min())
        if historical<limits['historical_XY_m']:return
        old=float(point_to_polylines(pts,prior).min())
        if old<limits['prior_route_m']:return
        return dict(metadata,points=pts,turn=turn,nearest_historical_XY_m=historical,nearest_prior_route_m=old)
    for incoming in links:
        pts=np.array(incoming['points']);length=float(np.linalg.norm(np.diff(pts[:,:2],axis=0),axis=1).sum())
        start=(length-a.length_m)/2
        c=candidate(pts,start,start+a.length_m,dict(link=incoming['idx'],outgoing_link=None,node=incoming['to_node_idx']))
        if c:candidates['main'].append(c)
        node=nodes[incoming['to_node_idx']]
        branching=len({r['to_node_idx']for r in byfrom[node['idx']]})>1 or len({r['from_node_idx']for r in byto[node['idx']]})>1
        if not branching and not node['on_stop_line']:continue
        for outgoing in byfrom[node['idx']]:
            joined=np.r_[pts,np.array(outgoing['points'])[1:]]
            c=candidate(joined,length-a.length_m/2,length+a.length_m/2,
                dict(link=incoming['idx'],outgoing_link=outgoing['idx'],node=node['idx']))
            if c:candidates['junction'].append(c)
    rng=np.random.default_rng(a.seed)
    for values in candidates.values():rng.shuffle(values)
    # Bounded backtracking avoids an early random segment precluding four valid
    # sites. Every acceptance criterion is geometric, before seeing RGB or GT.
    kinds=['junction','junction','main','main'];selected=[]
    def choose(depth):
        if depth==len(kinds):return True
        for c in candidates[kinds[depth]]:
            if any(min(float(point_to_polylines(c['points'],[r['points']]).min()),
                       float(point_to_polylines(r['points'],[c['points']]).min()))<limits['between_new_routes_m']for r in selected):continue
            selected.append(c)
            if choose(depth+1):return True
            selected.pop()
        return False
    print('AVAILABLE', {k:len(v)for k,v in candidates.items()},flush=True)
    if not choose(0):raise ValueError('No four qualifying geometry-only routes; preserve failure and prospectively choose another route length/protocol')
    routes=[]
    for i,(kind,c)in enumerate(zip(kinds,selected)):
        pts=c['points'];heading=math.degrees(math.atan2(*(pts[1,:2]-pts[0,:2])[::-1]))
        conditions=[[w,h]for w in range(6)for h in [1,3,5,7,13,17,19,23]];rng.shuffle(conditions)
        routes.append(dict(**{k:v for k,v in c.items()if k!='points'},
            route_id='compact01_'+kind+'_confirmation_'+str(i),role='confirmation',
            expected_support_stratum='map_crossing'if kind=='junction'else'map_link_midsection',
            points=pts.tolist(),conditions=conditions,
            start_pose=dict(location=dict(zip('xyz',map(float,pts[0]+[0,0,.35]))),rotation=dict(x=0.,y=0.,z=heading))))
    result=validate(np.concatenate([r['points']for r in routes]),np.concatenate([
        np.full(len(r['points']),r['route_id'])for r in routes]),a.geography,planned=True)
    if not result['passed']:raise ValueError('geometry verification failed: '+str(result['failed_checks']))
    spec=dict(version='compact-appearance-confirmation-plan-1',created_utc=datetime.now(timezone.utc).isoformat(),
        routes=routes,seed=a.seed,conditions=192,length_m=a.length_m,primary_frames_per_condition=5,
        capture_interval_seconds=2.,target_kph=5.,source_map_sha256=sha256_file(a.map_root/'link_set.json'),
        geography_spec_sha256=sha256_file(a.geography),geography=result,
        selection='Geometry-only seeded search; RGB/GT/model outcomes not inspected; all declared previous quality locations and plan paths excluded',
        scope='Same-map quality-location separation, not neural-training geographic independence; target-balanced by weather/hour, not a random-road prevalence survey')
    a.output.write_text(json.dumps(spec,indent=2,allow_nan=False)+'\n')
    print('PLAN READY',[(r['route_id'],r['link'])for r in routes],flush=True)


if __name__=='__main__':main()
