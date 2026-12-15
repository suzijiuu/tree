"""Read paired traces and extract features using the bundled packet processor."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common.metric_forest import output_path
from data.flow_features import feature_schema, flow_statistics, read_packets, interval_byte_features

DEFAULT_SOURCE = Path(__file__).resolve().parents[2]
BUNDLED_PROCESSOR = Path(__file__).with_name("processor.py")
DEFAULT_DATA = Path("/home/hwt/Fast_Flow_Corr/project2/datasets/dataall")
DEFAULT_SPLIT = DEFAULT_DATA / "splits/seed2026_ratio41_5_55_minpkts100"


def save_json(path, payload):
    output_path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def names_from_file(path):
    names = [s.strip() for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate connection names in {path}")
    for name in names:
        if Path(name).name != name or name in (".", ".."):
            raise ValueError(f"Invalid flow filename: {name}")
    return names


def read_splits(split_dir):
    split_dir = Path(split_dir)
    lists = {part: names_from_file(split_dir / f"{part}_pairs.txt") for part in ("train", "val", "test")}
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(lists[first]) & set(lists[second]):
            raise ValueError(f"Connections overlap between {first} and {second}")
    groups = {}
    records = split_dir / "records.jsonl"
    if records.exists():
        mapping = {}
        with records.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                mapping[record["name"]] = str(record["link_id"])
        for part, names in lists.items():
            missing = set(names) - mapping.keys()
            if missing:
                raise ValueError(f"Missing link_id records in {part}: {len(missing)}")
            groups[part] = sorted({mapping[name] for name in names})
        for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
            if set(groups[first]) & set(groups[second]):
                raise ValueError(f"link_id leakage between {first} and {second}")
    return lists, groups


def processor_path(source=None):
    if source is None or Path(source).name.casefold() in ('deephashing', 'metric_random'):
        return BUNDLED_PROCESSOR
    root = Path(source).resolve()
    if root == DEFAULT_SOURCE or root.name.casefold() == 'deephashing':
        return BUNDLED_PROCESSOR
    return root / "src/self_utils/processor.py"


def processor_from_config(config, source=DEFAULT_SOURCE):
    path = processor_path(source)
    if path == BUNDLED_PROCESSOR:
        from data.processor import DataProcessor
    else:
        spec = importlib.util.spec_from_file_location("metric_random_reference_processor", path)
        module = importlib.util.module_from_spec(spec)
        previous = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            spec.loader.exec_module(module)
        finally:
            sys.dont_write_bytecode = previous
        DataProcessor = module.DataProcessor
    processor = DataProcessor(config["features"], interval_size=config["interval_time"])
    return processor, hashlib.sha256(path.read_bytes()).hexdigest()


def read_trace(path, min_packet_size=100, merge_same_timestamp=True):
    """Same packet filtering and consecutive timestamp merging as tam_utils.load_raw_trace."""
    sample = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            ts, sizedir = float(parts[0]), int(float(parts[1]))
            if abs(sizedir) < min_packet_size:
                continue
            direction, size = np.sign(sizedir), abs(float(sizedir))
            if merge_same_timestamp and sample and sample[-1][0] == ts and sample[-1][2] == direction:
                sample[-1][1] += size
            else:
                sample.append([ts, size, direction])
    return np.asarray(sample, dtype=np.float32).reshape(-1, 3)


def flatten_features(trace, processor, input_size):
    processed = np.asarray(processor(trace), dtype=np.float32)
    fixed = np.zeros((input_size, processor.input_channels), dtype=np.float32)
    length = min(input_size, len(processed))
    fixed[:length] = processed[:length]
    return fixed.T.reshape(-1)


_WORKER_PROCESSOR = None


def _pair_features(raw_dir, name, preprocessing, processor):
    rows = []
    for side in ("inflow", "outflow"):
        path = Path(raw_dir) / side / name
        sequence = flatten_features(read_trace(path,
            min_packet_size=preprocessing.get('sequence_min_packet_size', 100),
            merge_same_timestamp=preprocessing.get('sequence_merge_same_timestamp', True)),
            processor, preprocessing["input_size"])
        packets = read_packets(path) if preprocessing.get("statistics", False) or preprocessing.get('interval_bytes') is not None else None
        if preprocessing.get("statistics", False):
            stats = flow_statistics(packets, **preprocessing.get("statistics_config", {}))
            sequence = np.concatenate((sequence, stats))
        if preprocessing.get('interval_bytes') is not None:
            sequence = np.concatenate((sequence, interval_byte_features(packets, **preprocessing['interval_bytes'])))
        rows.append(sequence)
    return rows


def _initialize_worker(preprocessing, source):
    global _WORKER_PROCESSOR
    _WORKER_PROCESSOR = processor_from_config(preprocessing, source)[0]


def _worker_pair(task):
    raw_dir, name, preprocessing = task
    return _pair_features(raw_dir, name, preprocessing, _WORKER_PROCESSOR)


def load_pairs(raw_dir, names, preprocessing, source=DEFAULT_SOURCE, progress=None, workers=1):
    if preprocessing["input_size"] < 1 or preprocessing["interval_time"] <= 0 or workers < 1:
        raise ValueError("input_size, interval_time and workers must be positive")
    if preprocessing.get("window_kwargs") is not None:
        raise ValueError("Only one full-flow code is supported; window_kwargs must be null")
    processor, digest = processor_from_config(preprocessing, source)
    dim = len(feature_schema(preprocessing)[0])
    x = np.empty((len(names), dim), dtype=np.float32)
    y = np.empty_like(x)
    def collect(rows):
        for i, (inflow, outflow) in enumerate(rows):
            x[i], y[i] = inflow, outflow
            if progress and ((i + 1) % 1000 == 0 or i + 1 == len(names)):
                progress(i + 1, len(names))
    if workers == 1:
        collect(_pair_features(raw_dir, name, preprocessing, processor) for name in names)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_initialize_worker, initargs=(preprocessing, source)) as pool:
            collect(pool.map(_worker_pair, ((raw_dir, name, preprocessing) for name in names), chunksize=16))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Preprocessing produced non-finite features")
    if processor_from_config(preprocessing, source)[1] != digest:
        raise ValueError("Reference processor changed during loading")
    return x, y, digest


def select_names(names, limit, seed):
    if limit < 0:
        raise ValueError("Limits must be zero (all) or positive")
    if limit and limit < len(names):
        ids = np.sort(np.random.default_rng(seed).choice(len(names), limit, replace=False))
        return [names[i] for i in ids]
    return list(names)
