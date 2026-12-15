"""Blocked Hamming evaluation; thresholds are selected on validation only."""
from __future__ import annotations
import numpy as np
from common.metric_forest import hamming_matrix
from encoding.hash_codes import PackedForestCodes, validate_packed_pair

def evaluate_codes(in_words, out_words, rule='distance', threshold=None, target_fpr=0.001, block_rows=128, report_target_fprs=None, matching_backend='cpu', matching_device='cuda', matching_row_block=4096, matching_col_block=4096):
    binary_codes = isinstance(in_words, PackedForestCodes)
    if binary_codes or isinstance(out_words, PackedForestCodes):
        validate_packed_pair(in_words, out_words)
    in_words, out_words = (np.asanyarray(in_words), np.asanyarray(out_words))
    n = len(in_words)
    leaf_codes = in_words.ndim == 2 and (not binary_codes)
    width = 2 * in_words.tree_count if binary_codes else in_words.shape[1] if leaf_codes else 64
    if width < 1 or out_words.ndim != in_words.ndim or (leaf_codes and out_words.shape[1] != width):
        raise ValueError('Incompatible code dimensions')
    offset = 2 * width
    if n != len(out_words) or n < 2 or block_rows < 1:
        raise ValueError('Evaluation requires aligned sides, at least two pairs, and positive block_rows')
    if rule not in ('distance', 'top2margin') or not 0 <= target_fpr <= 1:
        raise ValueError('Invalid association rule or target FPR')
    if report_target_fprs is not None and any((not np.isfinite(v) or not 0 <= v <= 1 for v in report_target_fprs)):
        raise ValueError('Invalid reporting FPR targets')
    if matching_backend not in ('cpu', 'deephashing'):
        raise ValueError('matching_backend must be cpu or deephashing')
    backend_info = None
    if matching_backend == 'deephashing':
        from evaluation.deephashing_matching import score_counts
        payload = score_counts(in_words, out_words, rule, block_rows, matching_device, matching_row_block, matching_col_block)
        positive_hist, negative_hist = (payload['positive'], payload['negative'])
        correct, fractional = (payload['correct'], payload['fractional'])
        backend_info = payload['timing']
    else:
        positive_hist = np.zeros(width + 1 if rule == 'distance' else 4 * width + 1, dtype=np.int64)
        negative_hist = np.zeros_like(positive_hist)
        row_best, row_second = (np.empty(n, dtype=np.int32), np.empty(n, dtype=np.int32))
        row_index = np.empty(n, dtype=np.int64)
        col_best = np.full(n, width + 1, dtype=np.int32)
        col_second = np.full(n, width + 1, dtype=np.int32)
        col_index = np.full(n, -1, dtype=np.int64)
        correct, fractional = (0, 0.0)
        for start in range(0, n, block_rows):
            end = min(n, start + block_rows)
            d = hamming_matrix(in_words[start:end], out_words).astype(np.int32)
            own = np.arange(start, end)
            best = d.argmin(axis=1)
            mins = d[np.arange(end - start), best]
            correct += int(np.sum(best == own))
            fractional += float(np.sum((d[np.arange(end - start), own] == mins) / np.sum(d == mins[:, None], axis=1)))
            if rule == 'distance':
                hist = np.bincount(d.ravel(), minlength=width + 1)
                pos = np.bincount(d[np.arange(end - start), own], minlength=width + 1)
                positive_hist += pos
                negative_hist += hist - pos
            else:
                row_best[start:end], row_index[start:end] = (mins, best)
                row_second[start:end] = np.partition(d, 1, axis=1)[:, 1]
                block_col_idx = d.argmin(axis=0)
                block_col_min = d[block_col_idx, np.arange(n)]
                block_col_second = np.partition(d, 1, axis=0)[1] if len(d) > 1 else np.full(n, width + 1)
                improve = block_col_min < col_best
                col_index[improve] = start + block_col_idx[improve]
                merged = np.stack((col_best, col_second, block_col_min, block_col_second))
                two = np.partition(merged, 1, axis=0)[:2]
                col_best, col_second = (two.min(axis=0), two.max(axis=0))
        if rule == 'top2margin':
            for start in range(0, n, block_rows):
                end = min(n, start + block_rows)
                d = hamming_matrix(in_words[start:end], out_words).astype(np.int32)
                rows, cols = (np.arange(start, end), np.arange(n))
                other_row = np.where(cols[None, :] == row_index[start:end, None], row_second[start:end, None], row_best[start:end, None])
                other_col = np.where(rows[:, None] == col_index[None, :], col_second[None, :], col_best[None, :])
                score = other_row + other_col - 2 * d
                eligible = np.ones(d.shape, dtype=bool)
                hist = np.bincount((score + offset)[eligible], minlength=4 * width + 1)
                own_eligible = eligible[np.arange(end - start), rows]
                pos = np.bincount((score[np.arange(end - start), rows] + offset)[own_eligible], minlength=4 * width + 1)
                positive_hist += pos
                negative_hist += hist - pos
    if rule == 'distance':
        thresholds = np.arange(-1, width + 1)
        tp = np.concatenate(([0], np.cumsum(positive_hist)))
        fp = np.concatenate(([0], np.cumsum(negative_hist)))
    else:
        thresholds = np.arange(-offset, offset + 2)
        tp = np.concatenate((np.cumsum(positive_hist[::-1])[::-1], [0]))
        fp = np.concatenate((np.cumsum(negative_hist[::-1])[::-1], [0]))
    fpr = fp / (n * (n - 1))
    if threshold is None:
        candidates = np.flatnonzero(fpr <= target_fpr)
        index = max(candidates, key=lambda k: (int(tp[k]), -int(fp[k]), int(thresholds[k]) if rule == 'top2margin' else -int(thresholds[k])))
    else:
        found = np.flatnonzero(thresholds == threshold)
        if not len(found):
            raise ValueError('Threshold outside the supported integer range')
        index = int(found[0])
    true_positive, false_positive = (int(tp[index]), int(fp[index]))
    false_negative, true_negative = (n - true_positive, n * (n - 1) - false_positive)
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / n
    result = {'pairs': n, 'association_rule': rule, 'threshold': int(thresholds[index]), 'threshold_units': ('leaf_mismatch_count' if rule == 'distance' else 'leaf_top2margin') if leaf_codes else 'hamming_distance' if rule == 'distance' else 'binary_top2margin' if binary_codes else 'half_dot_product_top2margin', 'target_fpr': target_fpr, 'tpr': recall, 'fpr': float(fpr[index]), 'precision': precision, 'recall': recall, 'f1': 2 * precision * recall / max(1e-12, precision + recall), 'recall_at_1': correct / n, 'tie_adjusted_recall_at_1': fractional / n, 'tp': true_positive, 'fp': false_positive, 'fn': false_negative, 'tn': true_negative}
    if report_target_fprs is not None:
        points = []
        for target in report_target_fprs:
            allowed = np.flatnonzero(fpr <= target)
            selected = max(allowed, key=lambda k: (int(tp[k]), -int(fp[k]), int(thresholds[k]) if rule == 'top2margin' else -int(thresholds[k])))
            t, f = (int(tp[selected]), int(fp[selected]))
            p, r = (t / max(1, t + f), t / n)
            points.append({'target_fpr': float(target), 'threshold': int(thresholds[selected]), 'tpr': r, 'fpr': float(fpr[selected]), 'precision': p, 'f1': 2 * p * r / max(1e-12, p + r), 'tp': t, 'fp': f})
        result['operating_points'] = points
    if backend_info is not None:
        result['matching_backend'] = 'deephashing'
        result['matching_timing'] = backend_info
    return result
