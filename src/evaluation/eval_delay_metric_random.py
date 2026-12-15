"""Median encoding/matching timings; preprocessing excluded and reported separately."""
from __future__ import annotations

import argparse
import time

import numpy as np

if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.data_io import save_json
from evaluation.eval_metric_random import add_evaluation_args, encode_for_matching, load_evaluation, parse_evaluation_args
from evaluation.metrics import evaluate_codes
from evaluation.prefix_gate import associate_prefix_codes


def measure(model, x, y, args, rule, threshold, count):
    rows = []
    gate = getattr(args, 'gate', None)
    for _ in range(args.repeats):
        start = time.perf_counter()
        wi, wo = encode_for_matching(model, x[:count], y[:count], args)
        feature_time = time.perf_counter() - start
        matching_start = time.perf_counter()
        matching_backend = getattr(args, 'matching_backend', 'cpu')
        if gate is not None:
            pairs, timing = associate_prefix_codes(wi, wo, threshold, args.matching_device)
            del pairs
        elif matching_backend == 'deephashing':
            from evaluation.deephashing_matching import associate_codes
            association, _ = associate_codes(wi, wo, threshold, rule=rule,
                device=args.matching_device, row_block=args.matching_row_block, col_block=args.matching_col_block)
            del association
        else:
            evaluate_codes(wi, wo, rule, threshold, target_fpr=args.target_fpr, block_rows=args.block_rows)
        matching_time = time.perf_counter() - matching_start
        rows.append({"feature_time": feature_time, "matching_and_metrics_time": matching_time,
                     "total_time": time.perf_counter() - start})
        if gate is not None:
            rows[-1].update(gpu_upload_time=timing['word_padding_transfer_seconds'],
                            gpu_similarity_time=timing['similarity_seconds'],
                            gpu_association_time=timing['association_seconds'])
    result = {key: float(np.median([row[key] for row in rows])) for key in rows[0]}
    code_bytes = wi.code_bytes_per_flow if gate is not None else wi.shape[1] * wi.itemsize
    result.update({"dataset_size": count, "flows_per_second": 2 * count / result["feature_time"],
                   "hash_bits": wi.n_bits, "code_bytes_per_flow": code_bytes,
                   "repeats": args.repeats, "matching_backend": matching_backend,
                   "matching_includes_metric_counts": matching_backend != "deephashing"})
    return result


def warmup(model, x, y, args, rule, threshold):
    if args.repeats < 1 or args.warmup_pairs < 2:
        raise ValueError("repeats must be positive and warmup_pairs >= 2")
    measure(model, x, y, args, rule, threshold, min(args.warmup_pairs, len(x)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_evaluation_args(parser)
    parser.add_argument("--sizes", nargs="+", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument('--warmup-pairs', type=int)
    args = parse_evaluation_args(parser, {key: ('timing', key) for key in ('sizes', 'repeats', 'warmup_pairs')})
    model, x, y, names, rule, threshold, preprocessing_seconds = load_evaluation(args)
    sizes = sorted(set(args.sizes))
    if any(size < 2 or size > len(x) for size in sizes):
        raise ValueError(f"sizes must be between 2 and {len(x)}; no duplicated flows are used")
    order = np.random.default_rng(args.seed).permutation(len(x))
    x, y = x[order], y[order]
    warmup(model, x, y, args, rule, threshold)
    rows = []
    for size in sizes:
        row = measure(model, x, y, args, rule, threshold, size)
        rows.append(row)
        print(row, flush=True)
    suffix = '_prefix_gate' if args.gate is not None else ''
    target = args.output or args.checkpoint.parent / f"timing_by_dataset_size{suffix}.json"
    save_json(target, {"preprocessing_seconds": preprocessing_seconds, "scope": "encoding + association evaluation",
                       "note": "deephashing backend times fixed-threshold association without metric counting; cpu backend includes metric counting",
                       "backend_requested": "auto", "association_rule": rule, "threshold": threshold,
                       "hash_encoding": args.hash_encoding,
                       "prefix_gate": str(args.prefix_gate.resolve()) if args.gate is not None else None,
                       "threshold_calibration": args.threshold_calibration, "rows": rows})
    print(f"results: {target}")


if __name__ == "__main__":
    main()
