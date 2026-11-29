"""Publish an operational hysteresis revision without changing the frozen GP.

The original Cal-normal 80th-percentile exit can latch after recovery when a
normal scene has a persistent higher score. Retain the calibrated entry and
require three low observations, but cap the hysteresis band at 10% of entry.
This is a temporal engineering rule, not an additional GT-calibrated guarantee.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import copy
import json
import math

from common.bridge import sha256_file


def revise(policy):
    result = copy.deepcopy(policy)
    entry = float(result['entry_score'])
    original = float(result['exit_score'])
    if not math.isfinite(entry) or not 0 <= original < entry:
        raise ValueError('finite nonnegative hysteresis boundaries required')
    result['exit_score'] = max(original, .9 * entry)
    result['operational_revision'] = dict(
        version=2, previous_exit_score=original,
        rule='max(original Cal-normal exit, 0.9 * unchanged entry)',
        reason='A recovered normal scene remained above the original exit and kept recording.',
        uses_confirmation_GT=False, changes_GP_or_entry=False,
        scope='Operational recovery correction; new native temporal QA is required. '
              'The original Cal entry statistics and offline 10%-budget benchmark remain unchanged.')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--previous-runtime', type=Path, required=True)
    p.add_argument('--version', required=True)
    a = p.parse_args()
    root = a.repo.resolve()
    previous = json.loads(a.previous_runtime.read_text())
    source = root / previous['event_policy']
    policy = revise(json.loads(source.read_text()))
    policy['previous_policy_sha256'] = sha256_file(source)
    policy['revision_source_sha256'] = sha256_file(Path(__file__))
    policy['revised_utc'] = datetime.now(timezone.utc).isoformat()
    policy_path = source.with_name('recording_policy_operational_v2.json')
    manifest_path = root / 'models/online' / (a.version + '.json')
    if policy_path.exists() or manifest_path.exists():
        raise ValueError('preserve existing operational revisions')
    policy_path.write_text(json.dumps(policy, indent=2, allow_nan=False) + '\n')
    current = dict(previous, runtime_version=a.version,
        event_policy=str(policy_path.relative_to(root)),
        recording_policy_sha256=sha256_file(policy_path),
        previous_runtime_sha256=sha256_file(a.previous_runtime),
        operational_policy_revision=2)
    manifest_path.write_text(json.dumps(current, indent=2) + '\n')
    (root / 'models/online/current.json').write_text(manifest_path.read_text())
    print(json.dumps(dict(runtime=a.version, entry=policy['entry_score'], exit=policy['exit_score'])))


if __name__ == '__main__':
    main()
