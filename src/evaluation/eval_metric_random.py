"""Evaluate unseen connections with the threshold stored from validation."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.data_io import load_pairs, read_splits, save_json, select_names
from encoding.hash_codes import HASH_ENCODINGS
from model.leaf_forest import LeafHashForest
from evaluation.metrics import evaluate_codes
from evaluation.matching_rules import ASSOCIATION_RULES, validation_threshold
from evaluation.prefix_gate import PrefixGate, evaluate_prefix_codes, hip_device
from common.configuration import add_config_argument, parse_configured


EVALUATION_MAPPING = {key: ('evaluation', key) for key in (
    'checkpoint', 'raw_dir', 'split_dir', 'source_root', 'split', 'limit', 'seed',
    'threshold', 'target_fpr', 'block_rows', 'output', 'preprocessing_workers',
    'association_rule', 'hash_encoding', 'matching_backend', 'matching_device', 'matching_row_block', 'matching_col_block', 'prefix_gate')}


def add_evaluation_args(parser):
    add_config_argument(parser)
    for name in ('checkpoint', 'raw-dir', 'split-dir', 'source-root', 'output'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--prefix-gate', type=Path,
                        help='Validation JSON for two-stage leaf_id3 screening on ROCm/HIP')
    parser.add_argument('--split', choices=('val', 'test'))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--threshold', type=int)
    parser.add_argument('--target-fpr', type=float)
    parser.add_argument('--block-rows', type=int)
    parser.add_argument('--preprocessing-workers', type=int)
    parser.add_argument('--matching-backend', choices=('cpu', 'deephashing'))
    parser.add_argument('--association-rule', choices=ASSOCIATION_RULES)
    parser.add_argument('--hash-encoding', choices=HASH_ENCODINGS,
                        help='Evaluation encoding (default: leaf_id3; use leaf_one_hot for trees with more than 8 leaves)')
    parser.add_argument('--no-top2margin', dest='association_rule', action='store_const', const='distance')
    parser.add_argument('--matching-device')
    parser.add_argument('--matching-row-block', type=int)
    parser.add_argument('--matching-col-block', type=int)


def parse_evaluation_args(parser, extra_mapping=None, argv=None):
    mapping = dict(EVALUATION_MAPPING)
    mapping.update(extra_mapping or {})
    args = parse_configured(parser, mapping, argv)
    if args.hash_encoding not in HASH_ENCODINGS:
        parser.error(f'invalid evaluation.hash_encoding: {args.hash_encoding!r}')
    if args.prefix_gate is not None and (args.hash_encoding, args.matching_backend, args.association_rule) != ('leaf_id3', 'deephashing', 'top2margin'):
        parser.error('--prefix-gate requires leaf_id3, the deephashing backend and top2margin')
    return args


def load_evaluation(args):
    if args.checkpoint is None:
        raise ValueError('Set evaluation.checkpoint in config or pass --checkpoint')
    model = LeafHashForest.load(args.checkpoint)
    model.validate_hash_encoding(args.hash_encoding)
    args.gate = None
    if args.prefix_gate is not None:
        args.gate = PrefixGate.load(args.prefix_gate, args.checkpoint)
        args.gate.validate_tree_count(len(model.inflow))
        hip_device(args.matching_device)
    meta = model.metadata
    splits, groups = read_splits(args.split_dir or meta["split_dir"])
    names = select_names(splits[args.split], args.limit, args.seed)
    if len(names) < 2:
        raise ValueError("At least two evaluation pairs are required")
    forbidden = set(meta["train_names"])
    if args.split == "test":
        forbidden |= set(meta["val_names"])
    if set(names) & forbidden:
        raise ValueError("Evaluation connections overlap with training/model selection")
    if groups and meta.get("split_groups"):
        forbidden_groups = set(meta["split_groups"]["train"])
        if args.split == "test":
            forbidden_groups |= set(meta["split_groups"]["val"])
        if set(groups[args.split]) & forbidden_groups:
            raise ValueError("Evaluation link_ids overlap with training/model selection")
    validation = meta["validation"]
    if args.target_fpr is None:
        args.target_fpr = validation["target_fpr"]
    rule = args.association_rule
    if args.threshold is None:
        args.threshold_calibration = validation_threshold(model, rule, args.matching_backend,
            args.raw_dir, args.source_root, args.preprocessing_workers, hash_encoding=args.hash_encoding)
        threshold = args.threshold_calibration['threshold']
    else:
        threshold = args.threshold
        args.threshold_calibration = {'threshold_origin': 'manual'}
    start = time.perf_counter()
    x, y, digest = load_pairs(args.raw_dir or meta["raw_dir"], names, meta["preprocessing"],
                              args.source_root or meta["source_root"],
                              lambda done, total: print(f"preprocessing {done}/{total}", flush=True), workers=args.preprocessing_workers)
    if digest != meta["processor_sha256"]:
        raise ValueError("Reference processor differs from the training checkpoint")
    return model, x, y, names, rule, threshold, time.perf_counter() - start


def encode_for_matching(model, x, y, args):
    gate = getattr(args, 'gate', None)
    if gate is not None:
        return gate.encode(model, x, 'inflow'), gate.encode(model, y, 'outflow')
    return (model.encode(x, 'inflow', hash_encoding=args.hash_encoding),
            model.encode(y, 'outflow', hash_encoding=args.hash_encoding))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_args(parser)
    args = parse_evaluation_args(parser)
    model, x, y, names, rule, threshold, preprocessing_seconds = load_evaluation(args)
    start = time.perf_counter()
    wi, wo = encode_for_matching(model, x, y, args)
    encoding_seconds = time.perf_counter() - start
    matching_start = time.perf_counter()
    if args.gate is None:
        metrics = evaluate_codes(wi, wo, rule, threshold, target_fpr=args.target_fpr, block_rows=args.block_rows,
                                 matching_backend=args.matching_backend, matching_device=args.matching_device,
                                 matching_row_block=args.matching_row_block, matching_col_block=args.matching_col_block)
        code_bytes, suffix = wi.shape[1] * wi.itemsize, ''
    else:
        metrics = evaluate_prefix_codes(wi, wo, threshold, args.target_fpr, args.block_rows, args.matching_device)
        metrics['prefix_gate']['calibration'] = str(args.prefix_gate.resolve())
        code_bytes, suffix = wi.code_bytes_per_flow, '_prefix_gate'
    matching_seconds = time.perf_counter() - matching_start
    metrics.update({"checkpoint": str(args.checkpoint.resolve()), "split": args.split,
                    "preprocessing_seconds": preprocessing_seconds, "encoding_seconds": encoding_seconds,
                    "matching_seconds": matching_seconds,
                    "encoding": ("packed 3-bit leaf IDs; one-hot Hamming distance"
                                 if args.hash_encoding == "leaf_id3" else model.metadata.get("encoding", "leaf_one_hot")),
                    "hash_encoding": args.hash_encoding,
                    "code_bytes_per_flow": code_bytes,
                    "code_components": wi.n_bits,
                    "hash_bits": wi.n_bits,
                    "maximum_hamming_distance": model.metadata.get("maximum_hamming_distance"),
                    "backend_requested": "auto",
                    "threshold_origin": args.threshold_calibration["threshold_origin"],
                    "threshold_calibration": args.threshold_calibration})
    target = args.output or args.checkpoint.parent / f"eval_{args.split}{suffix}.json"
    save_json(target, metrics)
    print(metrics)
    print(f"results: {target}")


if __name__ == "__main__":
    main()
