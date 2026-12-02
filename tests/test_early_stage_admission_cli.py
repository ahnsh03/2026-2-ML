"""Do not approve labels from mismatched scores or incomplete paired files."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


CLI = Path(__file__).resolve().parents[1] / 'scripts/experiments/early_stage_selection_20261202/prepare_admissions.py'


def setup_population(tmp_path):
    source, predictions = [], []
    for i in range(4):
        image, semantic = f'{i}.rgb.png', f'{i}.gt.png'
        (tmp_path / image).write_bytes(b'fixture')
        (tmp_path / semantic).write_bytes(b'fixture')
        source.append(dict(sample_id=str(i), image=image, semantic=semantic, pixel_sha256=str(i)*64))
        predictions.append(dict(sample_id=str(i), perception_identity=dict(checkpoint_sha256='a'*64),
            estimated_iou=.2+i*.1, environment_cluster=i%2, uses_ground_truth=False,
            pixel_sha256=str(i)*64, model_sha256='b'*64, profile='fixed-front', regions_sha256='c'*64))
    return source, predictions


def run(tmp_path, source, predictions, *extra):
    for name, data in [('source', source), ('predictions', predictions)]:
        (tmp_path / name).write_text(''.join(json.dumps(r)+'\n' for r in data))
    return subprocess.run([sys.executable, str(CLI), '--source-manifest', str(tmp_path/'source'),
        '--predictions', str(tmp_path/'predictions'), '--budgets', '2', '4', '--selection-seed', '7',
        '--output', str(tmp_path/'out'), *extra], capture_output=True, text=True)


@pytest.mark.parametrize('field', ['pixel_sha256', 'model_sha256'])
def test_score_provenance_mismatch_cannot_create_admissions(tmp_path, field):
    source, predictions = setup_population(tmp_path)
    predictions[0][field] = 'd'*64
    result = run(tmp_path, source, predictions)
    assert result.returncode != 0
    assert not (tmp_path/'out').exists()


def test_missing_semantic_prevents_every_approved_output(tmp_path):
    source, predictions = setup_population(tmp_path)
    (tmp_path/source[-1]['semantic']).unlink()
    result = run(tmp_path, source, predictions, '--join-existing-GT', '--data-root', str(tmp_path))
    assert result.returncode != 0
    assert 'Semantic file is absent' in result.stderr
    assert not (tmp_path/'out').exists()


def test_unknown_source_pixels_cannot_be_assumed_equal(tmp_path):
    source, predictions = setup_population(tmp_path)
    source[0].pop('pixel_sha256')
    result = run(tmp_path, source, predictions)
    assert result.returncode != 0
    assert not (tmp_path/'out').exists()


def test_valid_join_is_sealed_and_explicitly_preserves_rgb_decisions(tmp_path):
    source, predictions = setup_population(tmp_path)
    result = run(tmp_path, source, predictions, '--join-existing-GT', '--data-root', str(tmp_path))
    assert result.returncode == 0, result.stderr
    root = tmp_path/'out'
    seal = json.loads((root/'selection.json').read_text())
    assert (root/'_SELECTION_SEALED').read_text().strip() == hashlib.sha256((root/'selection.json').read_bytes()).hexdigest()
    assert seal['candidate_GT_arrays_opened'] is False
    for name, digest in seal['artifact_sha256'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest
        before = [json.loads(s) for s in (root/name).read_text().splitlines()]
        after = [json.loads(s) for s in (root/name.replace('_RGB', '_GT')).read_text().splitlines()]
        assert [r['sample_id'] for r in before] == [r['sample_id'] for r in after]
        assert all(r['admission_approved'] for r in after)
        assert not any(r['admission_approved'] for r in before)
