"""Validate review exports and optionally compare two declared reviewers."""
from pathlib import Path
import argparse
import hashlib
import json

from quality_estimation.visibility_label_qa import compare_reviewers, validate_annotations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--packet', type=Path, required=True)
    p.add_argument('--annotations', type=Path, required=True)
    p.add_argument('--second-reviewer', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('preserve earlier validation reports')
    packet = json.loads(a.packet.read_text())
    packet_sha = hashlib.sha256(a.packet.read_bytes()).hexdigest()
    for name, expected in packet['asset_sha256'].items():
        path = (a.packet.parent/name).resolve()
        path.relative_to(a.packet.parent.resolve())
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('review image changed after packet creation: '+name)
    ids = [r['case_id'] for r in packet['cases']]
    first = json.loads(a.annotations.read_text())
    report = dict(first=validate_annotations(first, packet_sha, ids))
    if a.second_reviewer:
        report['agreement'] = compare_reviewers(first, json.loads(a.second_reviewer.read_text()), packet_sha, ids)
    report.update(automatic_training_admission=False, physical_visibility_truth_certified=False)
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
