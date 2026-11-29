import json
import pytest
from common.bridge import sha256_file
from quality_estimation.fit_population import require_fitting_population


def test_explicitly_reclassified_history_is_not_silently_rejected(tmp_path):
    path = tmp_path / 'index.json'
    path.write_text(json.dumps(dict(quality_fit=dict(rows=[
        dict(sample_id='opened_history', cohort='old_confirmation', adaptation_role='quality_fit')]))))
    assert require_fitting_population(['opened_history'], path, dict(index_sha256=sha256_file(path)))


def test_current_heldout_role_is_rejected_even_if_cohort_says_train(tmp_path):
    path = tmp_path / 'index.json'
    path.write_text(json.dumps(dict(quality_fit=dict(rows=[
        dict(sample_id='heldout', cohort='train', adaptation_role='confirmation')]))))
    with pytest.raises(ValueError, match='held-out'):
        require_fitting_population(['heldout'], path, dict(index_sha256=sha256_file(path)))


def test_changed_role_index_cannot_relabel_a_bound_pack(tmp_path):
    path = tmp_path / 'index.json'
    path.write_text(json.dumps(dict(quality_fit=dict(rows=[
        dict(sample_id='heldout', adaptation_role='confirmation')]))))
    original = sha256_file(path)
    path.write_text(json.dumps(dict(quality_fit=dict(rows=[
        dict(sample_id='heldout', adaptation_role='quality_fit')]))))
    with pytest.raises(ValueError, match='source pack'):
        require_fitting_population(['heldout'], path, dict(index_sha256=original))
