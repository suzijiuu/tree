"""Statistics from unfiltered timestamp/signed-length packet records (seconds/bytes)."""
from __future__ import annotations
import numpy as np

STAT_NAMES = [
    'Total Fwd Packet', 'Total Bwd Packets',
    'Total Length of Fwd Packet', 'Total Length of Bwd Packet', 'Flow Duration',
    'down/Up Ratio', 'Flow Bytes/s', 'Flow Packets/s', 'FWD Packets/s', 'Bwd Packets/s',
    'Flow IAT Mean', 'Flow IAT Std', 'Fwd IAT Mean', 'Fwd IAT Std',
    'Bwd IAT Mean', 'Bwd IAT Std', 'Fwd Packet Length Mean', 'Fwd Packet Length Std',
    'Bwd Packet Length Mean', 'Bwd Packet Length Std', 'Fwd Bytes/Bulk Avg',
    'Bwd Bytes/Bulk Avg', 'Fwd Bulk Rate Avg', 'Bwd Bulk Rate Avg',
    'Active Mean', 'Active Std', 'Idle Mean', 'Idle Std',
]


def read_packets(path):
    rows = []
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 2:
                continue
            time, signed_size = float(parts[0]), float(parts[1])
            if not np.isfinite(time) or not np.isfinite(signed_size):
                raise ValueError(f'Nonfinite packet in {path}')
            if signed_size:
                rows.append((time, abs(signed_size), 1 if signed_size > 0 else -1))
    result = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
    if len(result) > 1 and np.any(np.diff(result[:, 0]) < 0):
        result = result[np.argsort(result[:, 0], kind='stable')]
    return result


def moments(values):
    return (float(np.mean(values)), float(np.std(values, ddof=0))) if len(values) else (0., 0.)


def bulk_stats(packets, direction, gap, minimum):
    # A bulk is a run of >= minimum packets in one direction, with adjacent gaps
    # <= gap; an intervening opposite-direction packet ends the run.
    bulks, current = [], []
    for packet in packets:
        if packet[2] != direction or (current and packet[0] - current[-1][0] > gap):
            if len(current) >= minimum:
                bulks.append(current)
            current = []
        if packet[2] == direction:
            current.append(packet)
    if len(current) >= minimum:
        bulks.append(current)
    if not bulks:
        return 0., 0.
    sizes = [sum(p[1] for p in group) for group in bulks]
    durations = [group[-1][0] - group[0][0] for group in bulks]
    # Zero-duration bulks contribute bytes but zero time, with total-rate zero if all are instantaneous.
    return float(np.mean(sizes)), float(sum(sizes) / sum(durations)) if sum(durations) > 0 else 0.


def flow_statistics(packets, active_idle_gap=5., bulk_gap=1., bulk_min_packets=4):
    if active_idle_gap <= 0 or bulk_gap <= 0 or bulk_min_packets < 2:
        raise ValueError('Invalid active/idle or bulk configuration')
    packets = np.asarray(packets, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(packets).all() or (len(packets) > 1 and np.any(np.diff(packets[:, 0]) < 0)):
        raise ValueError('Expected finite, chronologically ordered packets')
    if not len(packets):
        return np.zeros(len(STAT_NAMES), dtype=np.float32)
    times, sizes, directions = packets.T
    fwd, bwd = directions > 0, directions < 0
    nf, nb = int(fwd.sum()), int(bwd.sum())
    duration = float(times[-1] - times[0])
    rate = lambda value: float(value / duration) if duration > 0 else 0.
    iats = np.diff(times)
    breaks = np.flatnonzero(iats > active_idle_gap)
    starts, ends = np.r_[0, breaks + 1], np.r_[breaks, len(times) - 1]
    active = times[ends] - times[starts]
    fbulk = bulk_stats(packets, 1, bulk_gap, bulk_min_packets)
    bbulk = bulk_stats(packets, -1, bulk_gap, bulk_min_packets)
    result = [nf, nb, sizes[fwd].sum(), sizes[bwd].sum(), duration,
              nb / nf if nf else 0., rate(sizes.sum()), rate(len(times)), rate(nf), rate(nb),
              *moments(iats), *moments(np.diff(times[fwd])), *moments(np.diff(times[bwd])),
              *moments(sizes[fwd]), *moments(sizes[bwd]),
              fbulk[0],
              bbulk[0],
              fbulk[1],
              bbulk[1],
              *moments(active), *moments(iats[breaks])]
    result = np.asarray(result, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Statistics exceed float32 range')
    return result


def interval_byte_features(packets, bin_seconds=0.3, bins=120):
    """Unfiltered byte sums by direction, relative to the first packet; [0, horizon)."""
    if not np.isfinite(bin_seconds) or bin_seconds <= 0 or not isinstance(bins, int) or isinstance(bins, bool) or bins < 1:
        raise ValueError('Expected positive bin_seconds and integer bins')
    packets = np.asarray(packets, dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(packets).all() or (len(packets) > 1 and np.any(np.diff(packets[:, 0]) < 0)):
        raise ValueError('Expected finite, chronologically ordered packets')
    result = np.zeros((2, bins), dtype=np.float64)
    if len(packets):
        times, sizes, directions = packets.T
        if np.any(sizes < 0) or np.any(~np.isin(directions, [-1, 1])):
            raise ValueError('Expected absolute packet sizes and +/-1 directions')
        relative = times - times[0]
        edges = np.arange(bins + 1, dtype=np.float64) * bin_seconds
        keep = relative < edges[-1]
        indices = np.searchsorted(edges, relative[keep], side='right') - 1
        np.add.at(result, ((directions[keep] < 0).astype(int), indices), sizes[keep])
    result = result.astype(np.float32).reshape(-1)
    if not np.isfinite(result).all():
        raise ValueError('Byte sums exceed float32 range')
    return result


def feature_schema(preprocessing):
    names = [f'{channel}[{i}]' for channel in preprocessing['features']
             for i in range(preprocessing['input_size'])]
    groups = {channel: list(range(j * preprocessing['input_size'], (j + 1) * preprocessing['input_size']))
              for j, channel in enumerate(preprocessing['features'])}
    if preprocessing.get('statistics', False):
        offset = len(names)
        names.extend(STAT_NAMES)
        groups.update({name: [offset + i] for i, name in enumerate(STAT_NAMES)})
    byte_config = preprocessing.get('interval_bytes')
    if byte_config is not None:
        # Validate the same settings used by extraction, including for empty traces.
        interval_byte_features([], **byte_config)
        for channel in ('interval_bytes_up', 'interval_bytes_down'):
            offset = len(names)
            bins = byte_config.get('bins', 120)
            names.extend(f'{channel}[{i}]' for i in range(bins))
            groups[channel] = list(range(offset, offset + bins))
    return names, groups
