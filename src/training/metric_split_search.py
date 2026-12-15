"""Screen paired leaf splits using current retrieval-loss derivatives."""
from __future__ import annotations
import numpy as np

def split_linear_costs(ci, co, mi, mo, gradient):
    """Exact first-order cost of adding 2 Hamming bits to separated edges.

    Splitting a shared leaf changes only edges whose two sides are in that
    leaf. It never alters other edges or the fixed candidate-bank membership.
    """
    a = np.asarray([c[2][mi] for c in ci], dtype=float)
    b = np.asarray([c[2][mo] for c in co], dtype=float)
    weights = gradient[np.ix_(mi, mo)]
    normal = 2 * ((a @ weights.sum(axis=1))[:, None] + (b @ weights.sum(axis=0))[None, :] - 2 * (a @ weights @ b.T))
    flipped = 2 * weights.sum() - normal
    return (normal, flipped)

def gradient_pair_choices(ci, co, mi, mo, gradient, cfg, rng):
    if not ci or not co or (not cfg.node_gradient_pair_candidates):
        return np.array([], dtype=np.int64)
    normal, flipped = split_linear_costs(ci, co, mi, mo, gradient)
    paired = mi & mo
    if not np.any(paired):
        return np.array([], dtype=np.int64)
    a = np.asarray([c[2][paired] for c in ci], dtype=float)
    b = np.asarray([c[2][paired] for c in co], dtype=float)
    agreement = 1 - a.mean(axis=1)[:, None] - b.mean(axis=1)[None, :] + 2 * (a @ b.T) / a.shape[1]
    normal[agreement < cfg.node_min_pair_agreement] = np.inf
    flipped[1 - agreement < cfg.node_min_pair_agreement] = np.inf
    cost = np.minimum(normal, flipped).ravel()
    improving = np.flatnonzero(cost < -cfg.min_gain)
    order = rng.permutation(improving)
    chosen = order[np.argsort(cost[order], kind='stable')[:cfg.node_gradient_pair_candidates]]
    return chosen.astype(np.int64)

def fit_gradient_routes(sources, data, source_members, target_members, gradient, weights, features, cfg, rng, preferred=()):
    """Fix one side's route, optimize the opposite threshold over all boundaries.

    Both normal and reversed target routes use the exact first-order Hamming
    cost. Balance uses bootstrap multiplicities; paired agreement uses unique
    aligned connections, matching the final node checks. No guard data enter.
    """
    budget = min(len(sources), cfg.node_gradient_route_targets)
    paired = source_members & target_members
    if not budget or not np.any(paired) or (not len(features)):
        return []
    chosen = list(dict.fromkeys((int(i) for i in preferred)))[:budget]
    remaining = np.setdiff1d(np.arange(len(sources)), chosen)
    chosen.extend(rng.choice(remaining, budget - len(chosen), replace=False).tolist())
    source_routes = np.asarray([sources[i][2] for i in chosen], dtype=float)
    source_ids = np.flatnonzero(source_members)
    target_ids = np.flatnonzero(target_members)
    edge_weights = gradient[np.ix_(source_members, target_members)]
    a = source_routes[:, source_ids]
    base = 2 * (a @ edge_weights.sum(axis=1))
    coefficients = 2 * (edge_weights.sum(axis=0)[None, :] - 2 * (a @ edge_weights))
    total_cost = 2 * edge_weights.sum()
    paired_target = source_members[target_ids]
    paired_count = int(paired.sum())
    labels = source_routes[:, target_ids]
    agreement_base = np.sum((1 - labels) * paired_target[None, :], axis=1)
    agreement_delta = (2 * labels - 1) * paired_target[None, :]
    total = float(weights[target_ids].sum())
    minimum = max(cfg.min_samples_leaf, cfg.node_min_child_fraction * total)
    best_cost = np.full(budget, -cfg.min_gain)
    best = [None] * budget
    for feature in features:
        order = np.argsort(data[target_ids, feature], kind='stable')
        values = data[target_ids[order], feature]
        cumulative = np.cumsum(weights[target_ids[order]])[:-1]
        valid = (values[:-1] < values[1:]) & (cumulative >= minimum) & (total - cumulative >= minimum)
        if not np.any(valid):
            continue
        normal = base[:, None] + np.cumsum(coefficients[:, order], axis=1)[:, :-1]
        flipped = total_cost - normal
        agreement = (agreement_base[:, None] + np.cumsum(agreement_delta[:, order], axis=1)[:, :-1]) / paired_count
        normal[(agreement < cfg.node_min_pair_agreement) | ~valid[None, :]] = np.inf
        flipped[(1 - agreement < cfg.node_min_pair_agreement) | ~valid[None, :]] = np.inf
        costs = np.minimum(normal, flipped)
        for j in range(budget):
            boundary = int(np.argmin(costs[j]))
            if costs[j, boundary] < best_cost[j]:
                threshold = float(values[boundary]) / 2 + float(values[boundary + 1]) / 2
                best_cost[j] = costs[j, boundary]
                best[j] = (int(feature), threshold, data[:, feature] <= threshold)
    return [(sources[i], route) for i, route in zip(chosen, best) if route is not None]
