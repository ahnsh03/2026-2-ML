"""Measured quality-location separation; independent of RGB/GT/model outcomes."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from common.bridge import sha256_file


def point_to_polylines(points,polylines):
    points=np.asarray(points,float)
    starts=np.concatenate([p[:-1,:2]for p in polylines]);ends=np.concatenate([p[1:,:2]for p in polylines])
    direction=ends-starts;length=(direction*direction).sum(1)
    keep=length>0;starts,direction,length=starts[keep],direction[keep],length[keep]
    if not len(starts):raise ValueError('nondegenerate prior route segments required')
    result=[]
    for offset in range(0,len(points),128):
        delta=points[offset:offset+128,None,:2]-starts[None]
        fraction=np.clip((delta*direction).sum(2)/length,0,1)
        distance=np.linalg.norm(delta-fraction[:,:,None]*direction,axis=2)
        result.extend(distance.min(1))
    return np.asarray(result)


def references(specpath):
    spec=json.loads(Path(specpath).read_text())
    if spec['version']!='quality-location-geography-1':raise ValueError('unknown geography specification')
    names=[entry['asset_id']for entry in spec['historical_packs']]
    if len(set(names))!=len(names)or not set(spec['required_history_asset_ids']).issubset(names):
        raise ValueError('all declared historical location roles must be included')
    history=[];receipts=[]
    for entry in spec['historical_packs']:
        path=Path(entry['path'])
        if sha256_file(path)!=entry['sha256']:raise ValueError('historical geography pack changed')
        with np.load(path)as z:xy=np.asarray(z['xy'],float)
        if xy.ndim!=2 or xy.shape[1]!=2 or not len(xy)or not np.isfinite(xy).all():
            raise ValueError('complete finite historical XY coordinates required')
        history.extend(xy);receipts.append(dict(asset_id=entry['asset_id'],sha256=entry['sha256'],rows=len(xy)))
    polylines=[];seen=set()
    for entry in spec['prior_plans']:
        path=Path(entry['path'])
        if sha256_file(path)!=entry['sha256']:raise ValueError('prior plan geometry changed')
        for route in json.loads(path.read_text())['routes']:
            points=np.array(route['points'],float);key=points.tobytes()
            if key not in seen:polylines.append(points);seen.add(key)
    if not history or not polylines:raise ValueError('complete history and prior routes required')
    return spec,cKDTree(np.array(history)),polylines,receipts


def validate(points,groups,specpath,*,planned=False):
    points=np.asarray(points,float);groups=np.asarray(groups).astype(str)
    if points.ndim!=2 or points.shape[1]<2 or len(groups)!=len(points)or not np.isfinite(points).all():
        raise ValueError('finite aligned camera-pose XY and route IDs required')
    spec,tree,prior,history=references(specpath)
    h=tree.query(points[:,:2])[0];p=point_to_polylines(points,prior)
    limits=spec['planned_limits'if planned else'captured_limits'];routes={};failed=[]
    for group in np.unique(groups):
        take=groups==group;record=dict(rows=int(take.sum()),nearest_historical_XY_m=float(h[take].min()),
            nearest_prior_route_m=float(p[take].min()))
        routes[str(group)]=record
        if record['nearest_historical_XY_m']+1e-9<limits['historical_XY_m']:failed.append(str(group)+':historical_XY')
        if record['nearest_prior_route_m']+1e-9<limits['prior_route_m']:failed.append(str(group)+':prior_route')
    names=np.unique(groups);pairwise={}
    for i,left in enumerate(names):
        a=points[groups==left,:2]
        for right in names[i+1:]:
            b=points[groups==right,:2]
            distance=(min(float(point_to_polylines(a,[b]).min()),float(point_to_polylines(b,[a]).min()))
                if planned else float(cKDTree(a).query(b)[0].min()))
            pairwise[str(left)+' / '+str(right)]=distance
            if distance+1e-9<limits['between_new_routes_m']:failed.append(str(left)+'/'+str(right)+':between_routes')
    return dict(version='quality-location-geography-assessment-1',passed=not failed,failed_checks=failed,
        planned=planned,limits=limits,per_route=routes,pairwise_new_route_distance_m=pairwise,
        historical_references=history,unique_prior_routes=len(prior),source_specification_sha256=sha256_file(Path(specpath)),
        source_implementation_sha256=sha256_file(Path(__file__)),
        scope='Known quality-location XY separation on one simulator map. Correlated nearby views remain possible; NN-training geographic independence is not established.')


def validate_recipe(recipe):
    rows=[];groups=[]
    for path in recipe['plans']:
        for route in json.loads(Path(path).read_text())['routes']:
            if route['role']!='confirmation':continue
            rows.extend(route['points']);groups.extend([route['route_id']]*len(route['points']))
    return validate(np.array(rows),np.array(groups),recipe['geography_spec'],planned=True)
