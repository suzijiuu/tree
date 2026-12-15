"""Switchable matching postprocessing and validation-only threshold calibration.

`distance` bypasses top2margin and accepts d <= threshold.
`top2margin` accepts the bidirectional score >= threshold (the default).
"""
import hashlib
import time
import numpy as np

ASSOCIATION_RULES = ('top2margin', 'distance')


def threshold_counts(positive, negative, rule='top2margin'):
    """Return thresholds/TP/FP from most permissive to strictest acceptance."""
    if rule not in ASSOCIATION_RULES:
        raise ValueError(f'Unsupported association rule: {rule}')
    positive, negative = np.asarray(positive), np.asarray(negative)
    if positive.ndim != 1 or positive.shape != negative.shape or len(positive) < 2:
        raise ValueError('Expected equally sized one-dimensional histograms')
    if rule == 'distance':
        thresholds = np.arange(len(positive) - 1, -2, -1)
        tp = np.r_[np.cumsum(positive)[::-1], 0]
        fp = np.r_[np.cumsum(negative)[::-1], 0]
    else:
        offset = (len(positive) - 1) // 2
        thresholds = np.arange(-offset, offset + 2)
        tp = np.r_[np.cumsum(positive[::-1])[::-1], 0]
        fp = np.r_[np.cumsum(negative[::-1])[::-1], 0]
    return thresholds, tp, fp


def histogram_metrics(positive, negative, rule, threshold=None, target_fpr=1e-5, *, pairs=None):
    thresholds, tp, fp = threshold_counts(positive, negative, rule)
    positive_count, negative_count = int(np.sum(positive)), int(np.sum(negative))
    n = positive_count if pairs is None else pairs
    valid_counts = (negative_count == n * (n - 1) if pairs is None
                    else 0 <= positive_count <= n and 0 <= negative_count <= n * (n - 1))
    if n < 2 or not valid_counts or not 0 <= target_fpr <= 1:
        raise ValueError('Invalid aligned pair counts or target FPR')
    if threshold is None:
        candidates = np.flatnonzero(fp / (n * (n - 1)) <= target_fpr)
        index = max(candidates, key=lambda i: (int(tp[i]), -int(fp[i]), int(i)))
    else:
        found = np.flatnonzero(thresholds == threshold)
        if len(found) != 1:
            raise ValueError('Threshold outside supported integer range')
        index = int(found[0])
    t, f = int(tp[index]), int(fp[index])
    recall, precision = t / n, t / max(t + f, 1)
    return dict(pairs=n, negative_pairs=n * (n - 1), association_rule=rule,
                threshold=int(thresholds[index]), target_fpr=target_fpr,
                threshold_units='hamming_distance' if rule == 'distance' else 'binary_top2margin',
                tp=t, fp=f, fn=n-t, tn=n*(n-1)-f, tpr=recall, recall=recall,
                fpr=f/(n*(n-1)), precision=precision,
                f1=2*precision*recall/max(precision+recall, 1e-12))


def count_codes(a, b, rule='top2margin', backend='deephashing'):
    if rule not in ASSOCIATION_RULES:
        raise ValueError(f'Unsupported association rule: {rule}')
    if backend == 'deephashing':
        from evaluation.deephashing_matching import score_counts
        return score_counts(a, b, rule=rule)
    if backend != 'cpu':
        raise ValueError(f'Unsupported matching backend: {backend}')
    from evaluation.curves import cpu_score_counts
    positive, negative, rankings = cpu_score_counts(a, b, rule=rule)
    return dict(positive=positive, negative=negative, rankings=rankings, timing={})


def validation_threshold(model, rule, backend='deephashing', raw_dir=None,
                         source_root=None, workers=4, *, hash_encoding='leaf_one_hot'):
    """Reuse a compatible saved threshold, or recalibrate on saved VAL names only."""
    if rule not in ASSOCIATION_RULES:
        raise ValueError(f'Unsupported association rule: {rule}')
    meta = model.metadata
    saved = meta['validation']
    if saved['association_rule'] == rule:
        return dict(threshold=saved['threshold'], threshold_origin='validation_checkpoint',
                    validation=saved)
    from data.data_io import load_pairs
    names = list(meta['val_names'])
    if len(names) < 2 or set(names) & set(meta['train_names']):
        raise ValueError('Invalid validation names in checkpoint')
    before = time.perf_counter()
    x, y, digest = load_pairs(raw_dir or meta['raw_dir'], names, meta['preprocessing'],
                               source_root or meta['source_root'], workers=workers)
    if digest != meta['processor_sha256']:
        raise ValueError('Validation processor differs from checkpoint')
    encoding_options = {} if hash_encoding == 'leaf_one_hot' else {'hash_encoding': hash_encoding}
    a = model.encode(x, 'inflow', **encoding_options)
    b = model.encode(y, 'outflow', **encoding_options)
    payload = count_codes(a, b, rule, backend)
    result = histogram_metrics(payload['positive'], payload['negative'], rule,
                               target_fpr=saved['target_fpr'])
    return dict(threshold=result['threshold'], threshold_origin='validation_recalibrated',
                validation=result, calibration_seconds=time.perf_counter()-before,
                validation_names_sha256=hashlib.sha256('\n'.join(names).encode()).hexdigest())
