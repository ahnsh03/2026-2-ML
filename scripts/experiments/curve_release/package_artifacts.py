"""Package read-only CURVE study artifacts, checking the original training/evaluation receipts.

Outputs are deterministic ZIP files (no raw camera or Semantic images). Run only on an
artifact copy or with read-only source mounts. Existing files must match exactly.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

ARMS = ('Random', 'OLS', 'RF', 'GP')
ROUNDS = ('round1', 'round2', 'round3')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def obj(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


class Archive:
    def __init__(self):
        self.entries = {}

    def add(self, prefix, path, digest=None):
        data = path.read_bytes()
        actual = sha(data)
        name = f'{prefix}/{path.name}' if prefix else path.name
        if digest is not None and actual != digest:
            raise ValueError(f'Checksum mismatch: {path}')
        if name in self.entries:
            raise ValueError(f'Duplicate archive path: {name}')
        self.entries[name] = (data, actual)

    def tree(self, prefix, root, pattern):
        for path in sorted(root.rglob(pattern)):
            if path.is_file():
                parent = (Path(prefix) / path.relative_to(root).parent).as_posix()
                self.add(parent, path)

    def finish(self, output):
        listing = ''.join(f'{digest}  {name}\n' for name, (_, digest) in sorted(self.entries.items()))
        content = dict(self.entries)
        content['SHA256SUMS'] = (listing.encode(), None)
        with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.zip') as tmp:
            with zipfile.ZipFile(tmp.name, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                for name, (data, _) in sorted(content.items()):
                    entry = zipfile.ZipInfo(name, (2026, 12, 8, 0, 0, 0))
                    entry.external_attr = 0o100644 << 16
                    archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=3)
            data = Path(tmp.name).read_bytes()
            if output.exists():
                if sha(output.read_bytes()) != sha(data):
                    raise ValueError(f'Immutable archive differs: {output}')
            else:
                output.write_bytes(data)
        return {'file':output.name, 'bytes':len(data), 'sha256':sha(data), 'members':len(self.entries)}


def evaluation(archive, prefix, path, checkpoint, receipt=None):
    summary = obj(path / 'summary.json')
    if summary['checkpoint_sha256'] != checkpoint:
        raise ValueError('Wrong evaluation checkpoint')
    panels = summary['sets']
    if panels['confirmation']['rows'] != 2160 or len(panels['confirmation']['cells']) != 432:
        raise ValueError('Unexpected confirmation panel')
    archive.add(prefix, path/'summary.json', receipt)
    for panel, spec in panels.items():
        archive.add(prefix, path/(panel+'.npz'), spec['frames_sha256'])


def checkpoint(archive, prefix, path, parent, expected, milestone, run_digest):
    record = obj(path/'run.json')
    direct_parent = record.get('parent_perception_identity', {}).get('checkpoint_sha256', record['initial_checkpoint_sha256'])
    if ((path/'_SUCCESS').read_text().strip() != run_digest or record['status'] != 'complete'
            or direct_parent != parent or record['checkpoint_sha256'] != expected
            or record['steps'] != 18000 or record['new_rows'] != 4096):
        raise ValueError(f'Incomplete or inconsistent sealed checkpoint: {path}')
    archive.add(prefix, path/'run.json', run_digest)
    archive.add(prefix, path/'_SUCCESS')
    archive.add(prefix, path/'checkpoint.pt', expected)
    m = 'milestones/step_010000.pt'
    if milestone is not None and record['artifact_sha256'][m] != milestone:
        raise ValueError('Intermediate checkpoint differs from ledger')
    archive.add(prefix+'/milestones', path/m, record['artifact_sha256'][m])
    for name in ['protocol.json', 'summary.json', 'milestones/step_010000.json']:
        archive.add(str(Path(prefix) / Path(name).parent), path/name, record['artifact_sha256'][name])
    return record['artifact_sha256'][m]


def independent(args):
    root, results = args.bank/'three-round-corrected-20261207', args.runs/'three_round_corrected_20261207/results'
    release = obj(results/'release.json')
    if sha((results/'release.json').read_bytes()) != (results/'_SUCCESS').read_text().strip():
        raise ValueError('Independent release is unsealed')
    for name, digest in release['artifacts'].items():
        if sha((results/name).read_bytes()) != digest:
            raise ValueError(f'Invalid source ledger: {name}')
    weights = {(r['round'], r['arm'], r['step']):r for r in rows(results/'weights.csv')}
    if len(weights) != 24:
        raise ValueError('Expected 24 independent checkpoint entries')
    base = release['parent_sha256']
    models, selection, evidence = Archive(), Archive(), Archive()
    models.add('baseline', args.baseline, base)
    evaluation(evidence, 'evaluation/parent/m-v6/0', root/'evaluation/parent/m-v6/0', base)
    catalog = [('baseline','m-v6',0,'baseline/'+args.baseline.name,base,'')]
    for k in ROUNDS:
        src = root/k/'selection'
        meta = obj(src/'complete.json')
        evidence.add(k+'/selection', src/'scores.npz', meta['predictions_sha'])
        evidence.add(k+'/selection', src/'corrected_targets.npz', meta['targets_sha'])
        evidence.add(k+'/selection',src/'complete.json')
        evidence.tree(k+'/features', root/k/'features','*')
        for arm in ARMS:
            prefix = k+'/'+arm
            r, mid = weights[k,arm,'18000'], weights[k,arm,'10000']
            final = r['checkpoint_sha256']
            checkpoint(models,prefix,root/prefix/'model',base,final,mid['checkpoint_sha256'],r['verified_run_sha256'])
            for step,row,rel in [(18000,r,'checkpoint.pt'),(10000,mid,'milestones/step_010000.pt')]:
                catalog.append((k,arm,step,prefix+'/'+rel,row['checkpoint_sha256'],base))
                ep = 'evaluation/'+prefix+'/'+str(step)
                evaluation(evidence,ep,root/ep,row['checkpoint_sha256'])
            evidence.add(k+'/selection',src/(arm+'.json'),meta['arms'][arm]['ids_sha256'])
    source = root/'selectors'
    selectors = obj(source/'complete.json')
    selection.add('selectors', source/'complete.json')
    if len(selectors['fits']) != 15:
        raise ValueError('Expected three learned models across five geographic folds')
    for fit in selectors['fits']:
        prefix = f"selectors/fold{fit['fold']}"
        path = root/prefix
        for name,key in [(fit['model'],'sha256'),(fit['arm']+'_ref.npy','reference_sha'),('fit_ids.json','fit'),('cal_ids.json','calibration')]:
            if prefix+'/'+name not in selection.entries:
                selection.add(prefix,path/name,fit[key])
    for name,archive in [('independent-perception',models), ('independent-selectors',selection), ('independent-evidence',evidence)]:
        print(archive.finish(args.out/(name+'.zip')), flush=True)
    with (args.out/'independent-weights.csv').open('w',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('collection','method','step','member','sha256','parent_sha256'))
        writer.writerows(catalog)


def cumulative(args):
    raw, prev = args.bank/'cumulative-corrected-20261208', args.bank/'three-round-corrected-20261207'
    ledger = rows(args.runs/'cumulative_corrected_20261208/results/checkpoints.csv')
    for row in ledger:
        n, arm = int(row['round']),row['arm']
        if n == 1:
            continue
        k, prefix = f'round{n}', f'round{n}/{arm}'
        folder = raw/prefix
        parentroot = prev if n == 2 else raw
        parent = sha((parentroot/f'round{n-1}'/arm/'model/checkpoint.pt').read_bytes())
        if parent != row['parent_sha256'] or obj(folder/'lineage.json')['parent']['checkpoint_sha256'] != parent:
            raise ValueError('Wrong parent in cumulative study')
        archive = Archive()
        checkpoint(archive,prefix+'/model',folder/'model',parent,row['sha256'],None,row['run_sha256'])
        archive.add(prefix, folder/'lineage.json')
        selected = folder/'selected.json'
        spec = obj(selected)
        selected_hash = sha(selected.read_bytes())
        if (len(set(spec['ids'])) != 4096 or spec['parent'] != parent or
                (folder/'selected.sha256').read_text().strip() != selected_hash):
            raise ValueError('Invalid sealed admissions')
        archive.add(prefix,selected,obj(folder/'lineage.json')['selected'])
        ep = raw/'evaluation'/k/arm/'18000'
        evaluation(archive,prefix+'/evaluation',ep,row['sha256'],row['evaluation_sha256'])
        archive.add(prefix+'/model',folder/'model/parent_lineage.json')
        if arm != 'Random':
            path = folder/'selector'
            receipt = obj(path/'receipt.json')
            if receipt['parent'] != parent or len(receipt['folds']) != 5:
                raise ValueError('Selector identity differs from perception parent')
            archive.add(prefix+'/selector',path/'receipt.json')
            archive.add(prefix,folder/'scores.npz',spec['scores'])
            for fold in receipt['folds']:
                rel = f"fold{fold['fold']}"
                for file,key in [('model.npz' if arm=='GP' else 'model.joblib','model'),('ref.npy','reference'),('membership.json','membership')]:
                    archive.add(prefix+'/selector/'+rel,path/rel/file,fold[key])
        print(archive.finish(args.out/f'cumulative-{k}-{arm.lower()}.zip'),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=['independent','cumulative'])
    for arg in ('bank','runs','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    parser.add_argument('--baseline',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.study=='independent' and args.baseline is None:
        parser.error('independent requires --baseline')
    (independent if args.study=='independent' else cumulative)(args)
