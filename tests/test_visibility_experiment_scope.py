import pytest
from quality_estimation.experiment_scope import candidate_scope


def test_legacy_freezes_keep_their_explicit_validation_requirement():
    assert candidate_scope({})=='online_if_validated'


def test_research_scopes_and_unknown_values_cannot_silently_become_live_scopes():
    for scope in ['offline_only','diagnostic_only']:
        assert candidate_scope(dict(candidate_use=scope))!='online_if_validated'
    for scope in [None,'analysis','',True]:
        with pytest.raises(ValueError):candidate_scope(dict(candidate_use=scope))
