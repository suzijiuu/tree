"""Single JSON configuration for training/evaluation/timing; explicit CLI wins."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / 'configs/default.json'


def _merge(base, changes):
    result = copy.deepcopy(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path=DEFAULT_CONFIG):
    defaults = json.loads(DEFAULT_CONFIG.read_text(encoding='utf-8'))
    path = Path(path)
    if path.resolve() == DEFAULT_CONFIG.resolve():
        return defaults
    supplied=json.loads(path.read_text(encoding='utf-8'))
    # Historical opt snapshots retain their original launch parameters. Read only
    # the current schema; deleted experimental controls are not reintroduced.
    changes={section:{key:value for key,value in supplied.get(section,{}).items() if key in fields}
             for section,fields in defaults.items()}
    return _merge(defaults,changes)



def add_config_argument(parser):
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)


def parse_configured(parser, mapping, argv=None):
    probe = argparse.ArgumentParser(add_help=False)
    add_config_argument(probe)
    first, _ = probe.parse_known_args(argv)
    config = load_config(first.config)
    parser.set_defaults(**{dest: config[section][key] for dest, (section, key) in mapping.items()})
    args = parser.parse_args(argv)
    # argparse converts string defaults using argument types (including Path).
    args.project_config = config
    return args


def effective_config(args, mapping):
    config = copy.deepcopy(args.project_config)
    for dest, (section, key) in mapping.items():
        value = getattr(args, dest)
        config[section][key] = str(value) if isinstance(value, Path) else value
    return config
