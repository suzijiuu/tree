"""Joint node search for paired one-hot forests and bidirectional retrieval loss.

Each paired tree shares its topology and leaf order; sides learn separate split
features, thresholds and directions. Candidates must improve work and guard loss.
"""
from __future__ import annotations
import numpy as np
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import copy
from training.leaf_metric import LeafRetrievalObjective, retrieval_improves
from training.retrieval_bank import LeafRetrievalBankObjective, retrieval_pool_probe
from training.metric_split_search import gradient_pair_choices, fit_gradient_routes
from training.node_guard_search import review_node_trials

def training_rng(seed, stream, phase=0, round_no=0, tree=0, candidate=0):
    """Keyed streams: proposal counts cannot shift later samples or batches."""
    return np.random.default_rng(np.random.SeedSequence([seed, stream, phase, round_no, tree, candidate]))

def structure_digest(model):
    digest = hashlib.sha256()
    for side in (model.inflow, model.outflow):
        for tree in side:
            for key in ('feature', 'threshold', 'children_left', 'children_right', 'flip', 'leaf_code'):
                digest.update(np.ascontiguousarray(tree[key]).tobytes())
    return digest.hexdigest()

def constant_tree(dim):
    return {'feature': np.array([-2], dtype=np.int32), 'threshold': np.array([0.0]), 'children_left': np.array([-1], dtype=np.int32), 'children_right': np.array([-1], dtype=np.int32), 'flip': np.array([False]), 'leaf_code': np.array([0], dtype=np.int32), 'importance': np.zeros(dim), 'depth': 0}

def clone_tree(tree):
    return {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in tree.items()}

def leaf_depths(tree):
    result, stack = ({}, [(0, 0)])
    while stack:
        node, depth = stack.pop()
        if tree['children_left'][node] < 0:
            result[node] = depth
        else:
            stack.extend([(int(tree['children_left'][node]), depth + 1), (int(tree['children_right'][node]), depth + 1)])
    return result

def split_tree(tree, node, feature, threshold, flip, gain):
    child = len(tree['feature'])
    depth = leaf_depths(tree)[node]
    for key, values in [('feature', [-2, -2]), ('threshold', [0.0, 0.0]), ('children_left', [-1, -1]), ('children_right', [-1, -1]), ('flip', [False, False])]:
        tree[key] = np.r_[tree[key], np.array(values, dtype=tree[key].dtype)]
    tree['feature'][node], tree['threshold'][node] = (feature, threshold)
    tree['children_left'][node], tree['children_right'][node] = (child, child + 1)
    tree['flip'][node] = flip
    tree['depth'] = max(int(tree['depth']), depth + 1)
    tree['importance'][feature] += gain

def split_positions(base, position, left):
    """Insert left/right leaf positions at the parent position in DFS order."""
    result = base + (base > position)
    members = base == position
    result[members] = np.where(left[members], position, position + 1)
    return result.astype(np.int32)

def sample_features(available, budget, cfg, rng, shared=(), groups=None):
    """Reserve coverage for small feature groups without fixing feature indices."""
    shared = np.intersect1d(available, np.asarray(shared, dtype=np.int64))[:budget]
    projected = np.intersect1d(available, np.asarray((groups or {}).get('paired_canonical', []) + (groups or {}).get('paired_oblique', []) + (groups or {}).get('paired_pca', []), dtype=np.int64))
    remaining_projected = np.setdiff1d(projected, shared)
    quota = max(0, int(round(budget * cfg.node_projection_feature_fraction)) - len(np.intersect1d(projected, shared)))
    extra = rng.choice(remaining_projected, min(quota, len(remaining_projected), budget - len(shared)), replace=False)
    shared = np.r_[shared, extra]
    small = np.asarray(sorted({int(i) for indices in (groups or {}).values() if len(indices) <= cfg.node_small_group_max_size for i in indices}), dtype=np.int64)
    small = np.intersect1d(available, small)
    remaining_small = np.setdiff1d(small, shared)
    quota = max(0, int(round(budget * cfg.node_small_group_fraction)) - len(np.intersect1d(small, shared)))
    extra = rng.choice(remaining_small, min(quota, len(remaining_small), budget - len(shared)), replace=False)
    selected = np.r_[shared, extra]
    remaining = np.setdiff1d(available, selected)
    return np.r_[selected, rng.choice(remaining, min(budget - len(selected), len(remaining)), replace=False)]

def side_candidates(data, members, weights, cfg, rng, shared=(), groups=None):
    values = data[members]
    available = np.flatnonzero(np.ptp(values, axis=0) > 0)
    if not len(available):
        return []
    features = sample_features(available, cfg.node_candidate_features, cfg, rng, shared, groups)
    total = float(weights[members].sum())
    minimum = max(cfg.min_samples_leaf, cfg.node_min_child_fraction * total)
    candidates = []
    for feature in features:
        unique = np.unique(values[:, feature])
        order = np.argsort(values[:, feature])
        sorted_values = values[order, feature]
        cumulative = np.cumsum(weights[members][order])
        targets = np.rint(np.arange(1, cfg.node_candidate_thresholds + 1) * total / (cfg.node_candidate_thresholds + 1))
        indices = np.minimum(np.searchsorted(cumulative, targets), len(sorted_values) - 1)
        positions = np.unique(np.searchsorted(unique, sorted_values[indices], side='right') - 1)
        for pos in positions:
            if pos >= len(unique) - 1:
                continue
            threshold = float(unique[pos]) / 2 + float(unique[pos + 1]) / 2
            left = data[:, feature] <= threshold
            count = float(weights[members & left].sum())
            if count >= minimum and total - count >= minimum:
                candidates.append((int(feature), threshold, left))
    return candidates

def match_routes(sources, data, members, paired, weights, cfg, rng, groups=None, route_weights=None):
    """Fit target thresholds to source routing on paired TRAINING samples only.

    Search all distinct-value boundaries of a sampled target feature, rather
    than requiring both sides' preset quantiles to happen to align. Thresholds
    must satisfy balance/minimum-leaf constraints on all target members.
    Covariance ranks paired route correspondence, including reversed direction.
    """
    if not sources or not cfg.node_route_targets:
        return []
    available = np.flatnonzero(np.ptp(data[members], axis=0) > 0)
    features = sample_features(available, cfg.node_route_features, cfg, rng, groups=groups)
    chosen = rng.choice(len(sources), min(len(sources), cfg.node_route_targets), replace=False)
    targets = np.array([sources[i][2][paired] for i in chosen], dtype=float)
    fit_weights = weights if route_weights is None else route_weights
    wp = fit_weights[paired].astype(float)
    mass = wp.sum()
    source_means = targets @ wp / mass
    best_scores = np.full(len(chosen), -np.inf)
    best = [None] * len(chosen)
    member_ids = np.flatnonzero(members)
    total = weights[members].sum()
    minimum = max(cfg.min_samples_leaf, cfg.node_min_child_fraction * total)
    paired_ids = np.flatnonzero(paired)
    lookup = np.full(len(data), -1, dtype=int)
    lookup[paired_ids] = np.arange(len(paired_ids))
    for feature in features:
        order = member_ids[np.argsort(data[member_ids, feature], kind='stable')]
        values = data[order, feature]
        counts = np.cumsum(weights[order])[:-1]
        valid = (values[:-1] < values[1:]) & (counts >= minimum) & (total - counts >= minimum)
        if not np.any(valid):
            continue
        pair_weight = fit_weights[order] * paired[order]
        left_mass = np.cumsum(pair_weight)[:-1] / mass
        routed = np.zeros((len(chosen), len(order)))
        active = paired[order]
        routed[:, active] = targets[:, lookup[order[active]]] * fit_weights[order[active]]
        joint = np.cumsum(routed, axis=1)[:, :-1] / mass
        scores = np.abs(joint - source_means[:, None] * left_mass[None, :])
        scores[:, ~valid] = -np.inf
        for j in range(len(chosen)):
            boundary = int(np.argmax(scores[j]))
            score = scores[j, boundary]
            if score > best_scores[j]:
                threshold = float(values[boundary]) / 2 + float(values[boundary + 1]) / 2
                best_scores[j] = score
                best[j] = (int(feature), threshold, data[:, feature] <= threshold)
    return [(sources[int(i)], target) for i, target in zip(chosen, best) if target is not None]

def paired_choices(ci, co, paired, cfg, rng):
    """Screen paired routes on the working set, then score exact forest loss.

    Excess agreement over independent routing rewards balanced correspondence.
    Retain random exploration; validation/guard data never rank proposals here.
    """
    count = len(ci) * len(co)
    budget = min(count, cfg.node_pair_candidates)
    guided = min(budget, int(round(budget * cfg.node_guided_pair_fraction)))
    if guided:
        a = np.array([item[2][paired] for item in ci], dtype=float)
        b = np.array([item[2][paired] for item in co], dtype=float)
        covariance = a @ b.T / a.shape[1] - a.mean(1)[:, None] * b.mean(1)[None, :]
        score = np.abs(covariance).ravel()
        order = rng.permutation(count)
        selected = order[np.argsort(-score[order], kind='stable')[:guided]]
    else:
        selected = np.array([], dtype=int)
    remaining = np.setdiff1d(np.arange(count), selected)
    return np.r_[selected, rng.choice(remaining, budget - len(selected), replace=False)]


def shared_rule_proposals(ci, co, x, y, mi, mo, weights, cfg, rng, gradient):
    """Project both sides' quantile candidates onto the same feature and cut."""
    candidates = []
    total_i, total_o = weights[mi].sum(), weights[mo].sum()
    min_i = max(cfg.min_samples_leaf, cfg.node_min_child_fraction * total_i)
    min_o = max(cfg.min_samples_leaf, cfg.node_min_child_fraction * total_o)
    rules = dict.fromkeys((feature, cut) for feature, cut, _ in ci + co)
    for feature, cut in rules:
        left_i, left_o = x[:, feature] <= cut, y[:, feature] <= cut
        size_i, size_o = weights[mi & left_i].sum(), weights[mo & left_o].sum()
        if min_i <= size_i <= total_i - min_i and min_o <= size_o <= total_o - min_o:
            candidates.append(((feature, cut, left_i), (feature, cut, left_o)))
    if not candidates:
        return [], set()
    paired = mi & mo
    left_i = np.asarray([a[2][paired] for a, _ in candidates], dtype=float)
    left_o = np.asarray([b[2][paired] for _, b in candidates], dtype=float)
    agreement = (left_i == left_o).mean(axis=1)
    eligible = np.flatnonzero(agreement >= cfg.node_min_pair_agreement)
    covariance = (left_i * left_o).mean(axis=1) - left_i.mean(axis=1) * left_o.mean(axis=1)
    # The unrestricted search may try both relative orientations for each pair.
    budget = min(len(eligible), 2 * cfg.node_pair_candidates)
    guided = min(budget, round(budget * cfg.node_guided_pair_fraction))
    order = rng.permutation(eligible)
    selected = order[np.argsort(-covariance[order], kind='stable')[:guided]]
    remaining = np.setdiff1d(eligible, selected)
    chosen = np.r_[selected, rng.choice(remaining, budget - len(selected), replace=False)]
    gradient_keys = set()
    if gradient is not None and cfg.node_gradient_pair_candidates:
        ai = np.asarray([a[2][mi] for a, _ in candidates], dtype=float)
        bo = np.asarray([b[2][mo] for _, b in candidates], dtype=float)
        edges = gradient[np.ix_(mi, mo)]
        cost = 2 * (ai @ edges.sum(axis=1) + bo @ edges.sum(axis=0)
                    - 2 * np.sum((ai @ edges) * bo, axis=1))
        improving = order[cost[order] < -cfg.min_gain]
        extra = improving[np.argsort(cost[improving], kind='stable')[:cfg.node_gradient_pair_candidates]]
        for idx in np.setdiff1d(extra, chosen):
            a, b = candidates[idx]
            gradient_keys.add((a[0], a[1], b[0], b[1]))
        chosen = list(dict.fromkeys([*chosen, *extra]))
    return [candidates[idx] for idx in chosen], gradient_keys


def guard_routes_valid(guard, bit, position, left_i, left_o, cfg, diagnostics=None):
    diagnostics = diagnostics if diagnostics is not None else Counter()
    mi, mo = (guard.inflow[:, bit] == position, guard.outflow[:, bit] == position)
    paired = mi & mo
    if paired.sum() < cfg.node_min_paired_samples:
        diagnostics['guard_paired_support_reject'] += 1
        return False
    if np.mean(left_i[paired] == left_o[paired]) < cfg.node_min_pair_agreement:
        diagnostics['guard_agreement_reject'] += 1
        return False
    for members, left in ((mi, left_i), (mo, left_o)):
        fraction = float(left[members].mean())
        if fraction < cfg.node_min_child_fraction or fraction > 1 - cfg.node_min_child_fraction:
            diagnostics['guard_balance_reject'] += 1
            return False
    return True

def grow_candidate(model, bit, x, y, gx, gy, work, guard, rng, weights, rebuild=False, diagnostics=None, config=None):
    cfg = model.config if config is None else config
    diagnostics = diagnostics if diagnostics is not None else Counter()
    diagnostics['prototypes'] += 1
    if rebuild:
        ti, to = (constant_tree(model.input_dim), constant_tree(model.input_dim))
    else:
        ti, to = (clone_tree(model.inflow[bit]), clone_tree(model.outflow[bit]))
    gradient_rng = copy.deepcopy(rng) if cfg.node_gradient_pair_candidates else None
    gradient_fit_rng = copy.deepcopy(rng) if cfg.node_gradient_route_targets else None
    original_work, original_guard = (work.statistics(), guard.statistics())
    wi, wo = (model._apply_tree(x, ti), model._apply_tree(y, to))
    gi, go = (model._apply_tree(gx, ti), model._apply_tree(gy, to))
    local = work.fork(bit, wi, wo)
    checked = guard.fork(bit, gi, go)
    events = []
    shared_rule = cfg.node_split_rule == 'shared'
    for _ in range(cfg.node_splits_per_visit):
        leaves = leaf_depths(ti)
        if cfg.node_max_leaf_nodes is not None and len(leaves) >= cfg.node_max_leaf_nodes:
            diagnostics['leaf_budget_stop'] += 1
            break
        eligible = []
        for node, depth in leaves.items():
            if cfg.max_depth is not None and depth >= cfg.max_depth:
                diagnostics['depth_limit_leaf'] += 1
                continue
            position = int(ti['leaf_code'][node])
            mi, mo = (local.inflow[:, bit] == position, local.outflow[:, bit] == position)
            support = int(np.sum(mi & mo))
            minimum = max(cfg.min_samples_split, 2 * cfg.min_samples_leaf)
            if support >= cfg.node_min_paired_samples and min(weights[mi].sum(), weights[mo].sum()) >= minimum:
                eligible.append((support, node, position))
            else:
                diagnostics['insufficient_leaf_support'] += 1
        eligible.sort(reverse=True)
        if not eligible:
            diagnostics['no_eligible_leaf'] += 1
        if len(eligible) > cfg.node_leaf_candidates:
            chosen = rng.choice(len(eligible) - 1, cfg.node_leaf_candidates - 1, replace=False) + 1
            eligible = [eligible[0]] + [eligible[i] for i in chosen]
        before_work, before_guard = (local.statistics(), checked.statistics())
        trials = []
        gradient_trial_keys = set()
        gradient_fit_trial_keys = set()
        use_gradient = cfg.node_gradient_pair_candidates or (cfg.node_gradient_route_targets and not shared_rule)
        work_gradient = local.gradient_matrix() if use_gradient else None
        if work_gradient is not None:
            work_gradient *= local.distance_scale / 2
        for _, node, position in eligible:
            mi, mo = (local.inflow[:, bit] == position, local.outflow[:, bit] == position)
            paired = mi & mo
            groups = model.metadata.get('feature_groups', {})
            common = np.flatnonzero((np.ptp(x[mi], axis=0) > 0) & (np.ptp(y[mo], axis=0) > 0))
            shared = sample_features(common, int(round(cfg.node_candidate_features * cfg.node_shared_feature_fraction)), cfg, rng, groups=groups)
            ci, co = (side_candidates(x, mi, weights, cfg, rng, shared, groups), side_candidates(y, mo, weights, cfg, rng, shared, groups))
            if not ci or not co:
                diagnostics['no_side_candidates'] += 1
                continue
            if shared_rule:
                proposals, shared_gradient_keys = shared_rule_proposals(
                    ci, co, x, y, mi, mo, weights, cfg, rng, work_gradient)
                gradient_trial_keys.update((node, *key) for key in shared_gradient_keys)
            else:
                choices = paired_choices(ci, co, paired, cfg, rng)
                proposals = [(ci[int(choice) // len(co)], co[int(choice) % len(co)]) for choice in choices]
                matched = match_routes(ci, y, mo, paired, weights, cfg, rng, groups)
                matched += [(in_route, out_route) for out_route, in_route in match_routes(co, x, mi, paired, weights, cfg, rng, groups)]
                diagnostics['matched_route_proposals'] += len(matched)
                proposals += matched
            if work_gradient is not None and not shared_rule:
                existing = {(a[0], a[1], b[0], b[1]) for a, b in proposals}
                choices = gradient_pair_choices(ci, co, mi, mo, work_gradient, cfg, gradient_rng)
                diagnostics['gradient_screened_pairs'] += len(ci) * len(co)
                diagnostics['gradient_proposals'] += len(choices)
                for choice in choices:
                    a, b = (ci[int(choice) // len(co)], co[int(choice) % len(co)])
                    key = (a[0], a[1], b[0], b[1])
                    if key not in existing:
                        proposals.append((a, b))
                        existing.add(key)
                        gradient_trial_keys.add((node, *key))
                        diagnostics['gradient_unique_proposals'] += 1
                if cfg.node_gradient_route_targets:
                    out_features = sample_features(np.flatnonzero(np.ptp(y[mo], axis=0) > 0), cfg.node_gradient_route_features, cfg, gradient_fit_rng, groups=groups)
                    in_features = sample_features(np.flatnonzero(np.ptp(x[mi], axis=0) > 0), cfg.node_gradient_route_features, cfg, gradient_fit_rng, groups=groups)
                    fitted = fit_gradient_routes(ci, y, mi, mo, work_gradient, weights, out_features, cfg, gradient_fit_rng, preferred=np.asarray(choices) // len(co))
                    fitted += [(a, b) for b, a in fit_gradient_routes(co, x, mo, mi, work_gradient.T, weights, in_features, cfg, gradient_fit_rng, preferred=np.asarray(choices) % len(co))]
                    diagnostics['gradient_fitted_proposals'] += len(fitted)
                    for a, b in fitted:
                        key = (a[0], a[1], b[0], b[1])
                        if key not in existing:
                            proposals.append((a, b))
                            existing.add(key)
                            gradient_fit_trial_keys.add((node, *key))
                            diagnostics['gradient_fitted_unique_proposals'] += 1
            seen = set()
            for in_route, out_route in proposals:
                fi, threshold_i, left_i = in_route
                fo, threshold_o, normal_o = out_route
                key = (fi, threshold_i, fo, threshold_o)
                if key in seen:
                    continue
                seen.add(key)
                for flip in ((False,) if shared_rule else (False, True)):
                    diagnostics['route_trials'] += 1
                    left_o = normal_o ^ flip
                    if np.mean(left_i[paired] == left_o[paired]) < cfg.node_min_pair_agreement:
                        diagnostics['work_agreement_reject'] += 1
                        continue
                    a = split_positions(local.inflow[:, bit], position, left_i)
                    b = split_positions(local.outflow[:, bit], position, left_o)
                    stats = local.evaluate(bit, a, b)
                    if retrieval_improves(before_work, stats, cfg.min_gain):
                        trials.append((stats['loss'], node, position, fi, threshold_i, fo, threshold_o, flip, a, b, stats))
                    else:
                        diagnostics['work_loss_reject'] += 1

        def evaluate_guard_trial(trial):
            _, node, position, fi, threshold_i, fo, threshold_o, flip, a, b, stats = trial
            left_i, left_o = (gx[:, fi] <= threshold_i, (gy[:, fo] <= threshold_o) ^ flip)
            if not guard_routes_valid(checked, bit, position, left_i, left_o, cfg, diagnostics):
                diagnostics['guard_route_reject'] += 1
                return None
            ga = split_positions(checked.inflow[:, bit], position, left_i)
            gb = split_positions(checked.outflow[:, bit], position, left_o)
            return (ga, gb, checked.evaluate(bit, ga, gb))
        guard_extra_keys = gradient_fit_trial_keys
        selected, guard_review = review_node_trials(trials, guard_extra_keys, cfg, before_guard, evaluate_guard_trial, diagnostics)
        if selected is None:
            diagnostics['no_accepted_split'] += 1
            break
        trial, ga, gb, gs = selected
        _, node, position, fi, threshold_i, fo, threshold_o, flip, a, b, stats = trial
        gain = before_work['loss'] - stats['loss']
        split_tree(ti, node, fi, threshold_i, False, gain / 2)
        split_tree(to, node, fo, threshold_o, flip, gain / 2)
        model._number_leaves(ti)
        model._number_leaves(to)
        local.commit(bit, a, b)
        checked.commit(bit, ga, gb)
        origin = 'metric_gradient' if (node, fi, threshold_i, fo, threshold_o) in gradient_trial_keys else 'route_correlation_or_random'
        if (node, fi, threshold_i, fo, threshold_o) in gradient_fit_trial_keys:
            origin = 'metric_gradient_threshold'
        if origin.startswith('metric_gradient'):
            diagnostics['candidate_gradient_splits'] += 1
        if origin == 'metric_gradient_threshold':
            diagnostics['candidate_gradient_fitted_splits'] += 1
        events.append({'operation': 'split', 'proposal_source': origin, 'node': int(node), 'leaf_position': position, 'inflow_feature': fi, 'outflow_feature': fo, 'inflow_threshold': threshold_i, 'outflow_threshold': threshold_o, 'outflow_flip': flip, 'work_loss_before': before_work['loss'], 'work_loss_after': stats['loss'], 'guard_loss_before': before_guard['loss'], 'guard_loss_after': gs['loss'], 'joint_gain': gain})
        events[-1].update(guard_review)
        events[-1].update(work_positive_before=before_work['positive_distance_mean'], work_positive_after=stats['positive_distance_mean'], guard_positive_before=before_guard['positive_distance_mean'], guard_positive_after=gs['positive_distance_mean'])
        diagnostics['candidate_splits'] += 1
    after_work, after_guard = (local.statistics(), checked.statistics())
    if not events or not retrieval_improves(original_work, after_work, cfg.min_gain) or (not retrieval_improves(original_guard, after_guard, cfg.min_gain)):
        diagnostics['prototype_reject'] += 1
        return None
    return (ti, to, local.inflow[:, bit], local.outflow[:, bit], checked.inflow[:, bit], checked.outflow[:, bit], after_guard, after_work, events)

def _fit_joint_metric(model, x, y, progress, callback, pool):
    x, y = (model._input(x), model._input(y))
    if x.shape != y.shape or len(x) < 2:
        raise ValueError('Expected aligned connection pairs')
    cfg = model.config
    warm_start = bool(model.inflow)
    model.input_dim = x.shape[1]
    if warm_start:
        if len(model.inflow) != cfg.n_estimators or len(model.outflow) != cfg.n_estimators:
            raise ValueError('Initial checkpoint tree count differs from config')
        if cfg.node_split_rule == 'shared' and any(
            not np.array_equal(ti[key], to[key])
            for ti, to in zip(model.inflow, model.outflow)
            for key in ('feature', 'threshold', 'flip', 'children_left', 'children_right', 'leaf_code')
        ):
            raise ValueError('Shared split rules require a shared-rule initial checkpoint')
    else:
        model.inflow = [constant_tree(model.input_dim) for _ in range(cfg.n_estimators)]
        model.outflow = [constant_tree(model.input_dim) for _ in range(cfg.n_estimators)]
    model.metadata.update(algorithm_version=17, algorithm='joint_metric_node_forests', supervision='cross-side paired/unpaired flows; no connection-ID classification', encoding='concatenated shared-path leaf one-hot blocks; packed binary; bit Hamming distance', leaf_alignment='identical paired topology and DFS leaf positions; learned per-side features/thresholds/directions', feature_importance_method='metric_split_gain', feature_importance_note='Cumulative accepted split loss decrease; half joint gain attributed to each side. Includes initialization and metric rounds.', metric_loss_name='retrieval_softmax', objective_mode='listwise_retrieval', metric_loss='positive_weight*mean(d_pos**2) + retrieval_weight*mean(logsumexp((d_pos-d_candidate)/retrieval_temperature)); bidirectional retrieval', loss_parameters={key: getattr(cfg, key) for key in ('positive_weight', 'symmetric_loss', 'retrieval_weight', 'retrieval_temperature')}, initialization_history=[], metric_history=[], optimization_trace=[], node_split_trace=[])
    model.metadata['node_split_rule'] = cfg.node_split_rule
    if cfg.node_split_rule == 'shared':
        model.metadata['leaf_alignment'] = 'identical paired topology, DFS leaf positions and split rules'
    rng = training_rng(cfg.metric_seed, 0)
    guard_ids = rng.choice(len(x), min(len(x), cfg.guard_pairs), replace=False)
    gx, gy = (x[guard_ids], y[guard_ids])
    model.metadata['metric_guard_indices'] = guard_ids.tolist()

    def objective(a, b, batch_rng, batch_mode=None):
        bank = batch_mode != 'random'
        cls = LeafRetrievalBankObjective if bank else LeafRetrievalObjective
        extra = dict(bank_hard_negatives=cfg.bank_hard_negatives, bank_random_negatives=cfg.bank_random_negatives, bank_block_rows=cfg.bank_block_rows) if bank else {}
        return cls(a, b, cfg.batch_size, batch_rng, distance_scale=2 * (cfg.loss_distance_reference_trees / cfg.n_estimators if cfg.loss_distance_reference_trees else 1.0), positive_weight=cfg.positive_weight, symmetric_loss=cfg.symmetric_loss, retrieval_weight=cfg.retrieval_weight, retrieval_temperature=cfg.retrieval_temperature, **extra)

    def pass_over_forest(guard, phase, round_no):
        phase_id = 0 if phase == 'joint_initialization' else 1
        search_cfg = cfg
        if phase_id == 0 and cfg.stable_initialization:
            search_cfg = replace(cfg, node_constant_candidates=0, node_gradient_pair_candidates=0, node_gradient_route_targets=0, node_guard_fitted_candidates=0, node_guard_selection='first_improving')
        accepted = rejected = splits = gradient_splits = gradient_fitted_splits = 0
        diagnostics = Counter()
        constant_failures = []
        order_rng = training_rng(cfg.metric_seed, 1, phase_id, round_no)
        order = order_rng.permutation(cfg.n_estimators) if cfg.shuffle_tree_order else np.arange(cfg.n_estimators)
        sampling_digest = hashlib.sha256()
        work_sample_digest = hashlib.sha256()
        for step, bit in enumerate(order, 1):
            draws = min(len(x), cfg.node_pairs, cfg.metric_pairs, cfg.bootstrap_samples or len(x))
            sample_rng = training_rng(cfg.metric_seed, 2, phase_id, round_no, int(bit))
            ids, weights = np.unique(sample_rng.integers(0, len(x), size=draws), return_counts=True)
            sampling_digest.update(np.asarray([bit], dtype=np.int64).tobytes())
            sampling_digest.update(ids.tobytes())
            sampling_digest.update(weights.tobytes())
            work_sample_digest.update(np.asarray([bit], dtype=np.int64).tobytes())
            work_sample_digest.update(ids.tobytes())
            work_sample_digest.update(weights.tobytes())
            if len(ids) < 2:
                rejected += 1
                continue
            wx, wy = (x[ids], y[ids])
            work = objective(model.encode_leaf_ids(wx, 'inflow', prepared=True), model.encode_leaf_ids(wy, 'outflow', prepared=True), training_rng(cfg.metric_seed, 3, phase_id, round_no, int(bit)), batch_mode='random' if phase_id == 0 and cfg.stable_initialization else 'per_anchor_bank')
            for batch in work.batches:
                sampling_digest.update(batch.tobytes())
            for candidates in getattr(work, 'candidate_ids', []):
                sampling_digest.update(candidates.tobytes())
            before = guard.statistics()
            best = None
            count = cfg.metric_candidates
            if model.inflow[bit]['depth'] == 0:
                count = max(count, search_cfg.node_constant_candidates)
            seeds = range(count)

            def search(task):
                candidate, seed = task
                counts = Counter()
                result = grow_candidate(model, int(bit), wx, wy, gx, gy, work, guard, training_rng(cfg.metric_seed, 4, phase_id, round_no, int(bit), int(seed)), weights, rebuild=candidate % 2 == 1, diagnostics=counts, config=search_cfg)
                return (result, counts)
            tree_diagnostics = Counter()
            for result, counts in pool.map(search, enumerate(seeds)):
                diagnostics.update(counts)
                tree_diagnostics.update(counts)
                if result is not None and (best is None or (result[6]['loss'], result[7]['loss']) < (best[6]['loss'], best[7]['loss'])):
                    best = result
            if best is None:
                rejected += 1
                if model.inflow[bit]['depth'] == 0:
                    constant_failures.append({'tree': int(bit), 'search': dict(tree_diagnostics)})
            else:
                ti, to, wi, wo, gi, go, after, _, events = best
                model.inflow[bit], model.outflow[bit] = (ti, to)
                guard.commit(bit, gi, go)
                model.metadata['optimization_trace'].append({'phase': phase, 'round': round_no, 'tree': int(bit), 'before_guard': before, 'after_guard': after})
                for event in events:
                    model.metadata['node_split_trace'].append(dict(event, phase=phase, round=round_no, tree=int(bit)))
                accepted += 1
                splits += len(events)
                gradient_splits += sum((e.get('proposal_source', '').startswith('metric_gradient') for e in events))
                gradient_fitted_splits += sum((e.get('proposal_source') == 'metric_gradient_threshold' for e in events))
            if progress:
                progress(step, len(order), f'{phase}_round={round_no}', f'accepted_pairs={accepted}; node_splits={splits}')
        model._update_importance()
        model._update_structure_metadata()
        probe = {}
        if phase_id and cfg.guard_probe_pairs:
            probe = retrieval_pool_probe(guard.inflow, guard.outflow, probe_ids, cfg.retrieval_temperature, cfg.symmetric_loss, cfg.bank_block_rows, candidate_bank=guard)
        return {'visited_tree_count': len(order), 'visited_tree_indices': [int(i) for i in order], 'guard_pool_probe': probe, 'round': round_no, 'phase': phase, 'guard': guard.statistics(), 'accepted_updates': accepted, 'rejected_updates': rejected, 'accepted_node_splits': splits, 'hash_bits': model.metadata['hash_bits'], 'accepted_gradient_splits': gradient_splits, 'accepted_gradient_fitted_splits': gradient_fitted_splits, 'constant_trees': sum((t['depth'] == 0 for t in model.inflow)), 'search_diagnostics': dict(diagnostics), 'constant_tree_failures': constant_failures, 'sampling_digest': sampling_digest.hexdigest(), 'work_sample_digest': work_sample_digest.hexdigest(), 'negative_batch_mode': 'random' if phase_id == 0 and cfg.stable_initialization else 'per_anchor_bank'}
    warm = objective(model.encode_leaf_ids(gx, 'inflow', prepared=True), model.encode_leaf_ids(gy, 'outflow', prepared=True), training_rng(cfg.metric_seed, 5), batch_mode='random' if cfg.stable_initialization else 'per_anchor_bank')
    model.metadata['initialization_guard_batches'] = [ids.tolist() for ids in warm.batches]
    for round_no in range(1, (0 if warm_start else cfg.node_initialization_rounds) + 1):
        status = pass_over_forest(warm, 'joint_initialization', round_no)
        model.metadata['initialization_history'].append(status)
    model._update_importance()
    model._update_structure_metadata()
    guard = objective(model.encode_leaf_ids(gx, 'inflow', prepared=True), model.encode_leaf_ids(gy, 'outflow', prepared=True), training_rng(cfg.metric_seed, 6))
    model.metadata['initialization_digest'] = structure_digest(model)
    model.metadata['sampling_scheme'] = 'keyed streams v1; guard/order/work/proposals independent; negative grouping/banks adapt to incumbent training codes; guard candidates fixed after initialization'
    model.metadata['negative_batch_mode'] = 'per_anchor_bank'
    model.metadata['metric_guard_batches'] = [ids.tolist() for ids in guard.batches]
    check_hash = hashlib.sha256(np.asarray(guard_ids, dtype=np.int64).tobytes())
    for ids in guard.batches:
        check_hash.update(np.asarray(ids, dtype=np.int64).tobytes())
    for candidates in getattr(guard, 'candidate_ids', []):
        check_hash.update(candidates.tobytes())
    model.metadata['metric_guard_digest'] = check_hash.hexdigest()
    probe_ids = training_rng(cfg.metric_seed, 8).choice(len(gx), min(len(gx), cfg.guard_probe_pairs), replace=False)
    model.metadata['guard_probe_indices'] = probe_ids.tolist()
    model.metadata['guard_candidate_bank_sizes'] = [list(c.shape) for c in getattr(guard, 'candidate_ids', [])]
    status = {'guard_pool_probe': retrieval_pool_probe(guard.inflow, guard.outflow, probe_ids, cfg.retrieval_temperature, cfg.symmetric_loss, cfg.bank_block_rows, candidate_bank=guard) if cfg.guard_probe_pairs else {}, 'round': 0, 'phase': 'joint_initialization_complete', 'guard': guard.statistics(), 'accepted_updates': 0, 'accepted_node_splits': 0, 'hash_bits': model.metadata['hash_bits'], 'constant_trees': sum((t['depth'] == 0 for t in model.inflow))}
    model.metadata['metric_history'].append(status)
    if callback and callback(model, status) is False:
        return model
    for round_no in range(1, cfg.metric_rounds + 1):
        status = pass_over_forest(guard, 'joint_metric', round_no)
        model.metadata['metric_history'].append(status)
        if callback and callback(model, status) is False:
            break
    return model

def fit_joint_metric(model, x, y, progress=None, callback=None):
    with ThreadPoolExecutor(max_workers=model.config.n_jobs) as pool:
        return _fit_joint_metric(model, x, y, progress, callback, pool)
