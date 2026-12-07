"""Keep quarantined files out of experiment inputs."""

from pathlib import Path


def experiment_path(value):
    path = Path(value).expanduser()
    resolved = path.resolve()
    for candidate in (path, resolved):
        if any(part.casefold() == '.quarantine' for part in candidate.parts):
            raise ValueError(f'Quarantined files are for recovery only: {path}')
    return resolved
