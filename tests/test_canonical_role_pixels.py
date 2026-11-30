import numpy as np
import pytest
from scripts.experiments.visibility_cycle_20261130.combine_roles import canonical_role_rows


def test_legacy_index_digest_is_backfilled_without_mutating_source():
    original=dict(sample_id='historical',expected_pixel_sha256='verified')
    parts=[dict(rows=[original],data=dict(pixel_sha256=np.array(['verified'])))]
    rows,pixels=canonical_role_rows(parts,'calibration')
    assert pixels==['verified']and rows[0]['pixel_sha256']=='verified'
    assert 'pixel_sha256'not in original
    original['expected_pixel_sha256']='different'
    with pytest.raises(ValueError):canonical_role_rows(parts,'calibration')
