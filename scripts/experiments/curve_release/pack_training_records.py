"""Archive signed training records from completed runs, storing shared replay files once."""
import argparse
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def entry(name):
    z=ZipInfo(name,(2026,12,8,0,0,0))
    z.external_attr=0o100644<<16
    z.compress_type=ZIP_DEFLATED
    return z


def package(root, stages, destination):
    members=[]
    stored={}
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        work=Path(tmp)/destination.name
        with ZipFile(work,'w',compression=ZIP_DEFLATED,compresslevel=3) as archive:
            for n in stages:
                for arm in ('Random','OLS','RF','GP'):
                    path=root/f'round{n}'/arm/'model'
                    run_bytes=(path/'run.json').read_bytes()
                    run_hash=hashlib.sha256(run_bytes).hexdigest()
                    run=json.loads(run_bytes)
                    marker=(path/'_SUCCESS').read_bytes()
                    if marker.decode().strip()!=run_hash or run['status']!='complete' or run['steps']!=18000:
                        raise ValueError(f'Unsealed training record: {path}')
                    digests={**run['artifact_sha256'],'run.json':run_hash,'_SUCCESS':hashlib.sha256(marker).hexdigest()}
                    for name,digest in sorted(digests.items()):
                        if name.endswith('.pt'):
                            continue
                        file=Path(name)
                        if file.is_absolute() or '..' in file.parts:
                            raise ValueError('Unsafe training member path')
                        member=f'round{n}/{arm}/model/{name}'
                        if digest not in stored:
                            actual=hashlib.sha256()
                            with (path/name).open('rb') as source, archive.open(entry(member),'w') as target:
                                for buf in iter(lambda:source.read(1<<20),b''):
                                    actual.update(buf)
                                    target.write(buf)
                            if actual.hexdigest()!=digest:
                                raise ValueError(f'Training artifact checksum mismatch: {member}')
                            stored[digest]=member
                        members.append((member,stored[digest],digest))
            index=StringIO()
            w=csv.writer(index,lineterminator='\n')
            w.writerow(('original_path','stored_path','sha256'))
            w.writerows(members)
            archive.writestr(entry('training-files.csv'),index.getvalue().encode())
            sums={name:digest for digest,name in stored.items()}
            sums['training-files.csv']=hashlib.sha256(index.getvalue().encode()).hexdigest()
            archive.writestr(entry('SHA256SUMS'),''.join(f'{dg}  {name}\n' for name,dg in sorted(sums.items())).encode())
        if destination.exists():
            with work.open('rb') as generated,destination.open('rb') as current:
                if hashlib.file_digest(generated,'sha256').digest()!=hashlib.file_digest(current,'sha256').digest():
                    raise ValueError(f'Existing immutable archive differs: {destination}')
        else:
            work.replace(destination)
    print(len(members),'signed file references;',len(stored),'unique training records;',destination.stat().st_size,'archive bytes')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',choices=['independent','cumulative'])
    p.add_argument('bank',type=Path,help='Read-only root of this study with round directories')
    p.add_argument('output',type=Path)
    args=p.parse_args()
    package(args.bank,(1,2,3) if args.study=='independent' else (2,3),args.output)
