"""Keep launch artifacts with their run and sweep artifacts in _management."""
from pathlib import Path
import json

LAUNCH_CONFIG = 'launch_config.json'
LAUNCH_LOG = 'launcher.log'


def management_file(output, name):
    directory = Path(output) / '_management'
    directory.mkdir(parents=True, exist_ok=True)
    return directory / name


def stage_config(run, config):
    run = Path(run)
    if Path(config['training']['run_dir']).resolve() != run.resolve():
        raise ValueError('Launch config run_dir differs from its output directory')
    run.mkdir(parents=True, exist_ok=False)
    path = run / LAUNCH_CONFIG
    path.write_text(json.dumps(config, indent=2) + '\n')
    return path


def create_training_directory(run):
    """Accept only a fresh directory or a launch-only directory; never reuse results."""
    run = Path(run)
    if not run.exists():
        run.mkdir(parents=True, exist_ok=False)
        return
    entries = {p.name for p in run.iterdir()}
    if LAUNCH_CONFIG not in entries or not entries <= {LAUNCH_CONFIG, LAUNCH_LOG}:
        raise FileExistsError(f'Refusing to overwrite training directory: {run}')
    config = json.loads((run / LAUNCH_CONFIG).read_text())
    if Path(config['training']['run_dir']).resolve() != run.resolve():
        raise ValueError('Staged launch config points to another run')
