"""Explicit publication scope for prospective review-policy experiments."""


def candidate_scope(spec):
    scope=spec.get('candidate_use','online_if_validated')
    if scope not in ['online_if_validated','offline_only','diagnostic_only']:
        raise ValueError('unknown experiment candidate publication scope')
    return scope
