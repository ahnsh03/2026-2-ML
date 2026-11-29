"""Require explicit current fitting roles while preserving historical cohorts."""
from pathlib import Path
import json
from common.bridge import sha256_file


def require_fitting_population(ids, index_path, pack_receipt):
    index_path = Path(index_path)
    digest = sha256_file(index_path)
    if pack_receipt.get('index_sha256') != digest:
        raise ValueError('fitting-role index differs from the source pack')
    index = json.loads(index_path.read_text())
    if 'quality_fit' not in index:
        raise ValueError('an explicit quality_fit population is required')
    rows = index['quality_fit']['rows']
    expected = [r['sample_id'] for r in rows]
    if list(ids) != expected or len(set(expected)) != len(expected):
        raise ValueError('fitting-role membership/order differs')
    if any(r.get('adaptation_role') != 'quality_fit' for r in rows):
        raise ValueError('held-out roles cannot enter GP or context fitting')
    # cohort may retain the name of a previously opened historical capture.
    # Reclassification is explicit in the hash-bound current index, never
    # inferred from file names, image appearance or a score.
    return digest
