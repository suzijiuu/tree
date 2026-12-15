"""CPU reference threshold histograms for packed forest codes."""
import numpy as np
from common.metric_forest import hamming_matrix

def cpu_score_counts(a, b, block_rows=128, rule='top2margin'):
    if rule not in ('distance', 'top2margin'):
        raise ValueError('Unsupported association rule')
    n = len(a)
    width = 2 * a.tree_count
    offset = 2 * width
    if len(b) != n or n < 2 or block_rows < 1:
        raise ValueError('Expected aligned codes and positive block size')
    row_best = np.empty(n, dtype=np.int32)
    row_second = row_best.copy()
    row_index = np.empty(n, dtype=np.int64)
    col_best = np.full(n, width + 1, dtype=np.int32)
    col_second = col_best.copy()
    col_index = np.full(n, -1, dtype=np.int64)
    cols = np.arange(n)
    correct, fractional = (0, 0.0)
    positive = np.zeros(width + 1 if rule == 'distance' else 4 * width + 1, dtype=np.int64)
    negative = positive.copy()
    for start in range(0, n, block_rows):
        end = min(n, start + block_rows)
        d = hamming_matrix(a[start:end], b)
        best = d.argmin(1)
        row_index[start:end] = best
        own = np.arange(start, end)
        minimum = d[np.arange(end - start), best]
        correct += int(np.sum(best == own))
        fractional += float(np.sum((d[np.arange(end - start), own] == minimum) / np.sum(d == minimum[:, None], axis=1)))
        if rule == 'distance':
            pos = np.bincount(d[np.arange(end-start), own], minlength=len(positive))
            positive += pos
            negative += np.bincount(d.ravel(), minlength=len(positive)) - pos
            continue
        row_best[start:end] = d[np.arange(end - start), best]
        row_second[start:end] = np.partition(d, 1, axis=1)[:, 1]
        cb = d.argmin(0)
        minimum = d[cb, cols]
        second = np.partition(d, 1, axis=0)[1] if len(d) > 1 else np.full(n, width + 1)
        improved = minimum < col_best
        col_index[improved] = start + cb[improved]
        two = np.partition(np.stack((col_best, col_second, minimum, second)), 1, axis=0)[:2]
        col_best, col_second = (two.min(0), two.max(0))
    if rule == 'distance':
        return positive, negative, dict(recall_at_1=correct/n, tie_adjusted_recall_at_1=fractional/n)
    for start in range(0, n, block_rows):
        end = min(n, start + block_rows)
        rows = np.arange(start, end)
        d = hamming_matrix(a[start:end], b)
        other_row = np.where(cols[None, :] == row_index[start:end, None], row_second[start:end, None], row_best[start:end, None])
        other_col = np.where(rows[:, None] == col_index[None, :], col_second[None, :], col_best[None, :])
        score = other_row + other_col - 2 * d
        all_hist = np.bincount((score + offset).ravel(), minlength=len(positive))
        pos = np.bincount(score[np.arange(end - start), rows] + offset, minlength=len(positive))
        positive += pos
        negative += all_hist - pos
    if positive.sum() != n or negative.sum() != n * (n - 1):
        raise AssertionError('Pair counts differ')
    return (positive, negative, dict(recall_at_1=correct / n, tie_adjusted_recall_at_1=fractional / n))
