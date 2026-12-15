"""Structural pruning for forests with aligned inflow and outflow trees."""
import copy
from dataclasses import replace

import numpy as np

from model.leaf_forest import LeafHashForest


def active_indices(model):
    """Retain a pair if either side has a split."""
    return [i for i, (left, right) in enumerate(zip(model.inflow, model.outflow))
            if len(left['feature']) > 1 or len(right['feature']) > 1]


def retain(model, indices):
    indices = [int(i) for i in indices]
    if not indices:
        raise ValueError('Every tree pair is constant; there are no active trees to recover')
    result = copy.deepcopy(model)
    result.inflow = [result.inflow[i] for i in indices]
    result.outflow = [result.outflow[i] for i in indices]
    result.config = replace(result.config, n_estimators=len(indices))
    result.metadata['pruning_source_tree_indices'] = indices
    result._update_importance()
    result._update_structure_metadata()
    return result


def truncate_tree(tree, max_depth):
    """Copy reachable nodes in preorder and renumber the aligned leaves."""
    fields = ('feature', 'threshold', 'children_left', 'children_right', 'flip')
    nodes = {key: [] for key in fields}
    leaf_values = dict(zip(fields, (-2, 0, -1, -1, False)))
    deepest = 0

    def visit(node, depth):
        nonlocal deepest
        deepest = max(deepest, depth)
        dest = len(nodes['feature'])
        leaf = depth >= max_depth or tree['children_left'][node] < 0
        for key in fields:
            nodes[key].append(leaf_values[key] if leaf else tree[key][node])
        if not leaf:
            for key in ('children_left', 'children_right'):
                nodes[key][dest] = visit(int(tree[key][node]), depth + 1)
        return dest

    visit(0, 0)
    result = {key: np.asarray(values, dtype=tree[key].dtype) for key, values in nodes.items()}
    result['importance'] = tree['importance'].copy()  # Historical split gains.
    result['depth'] = deepest
    LeafHashForest._number_leaves(result)
    return result


def truncate(model, max_depth):
    result = copy.deepcopy(model)
    for side in ('inflow', 'outflow'):
        setattr(result, side, [truncate_tree(tree, max_depth) for tree in getattr(result, side)])
    result.config = replace(result.config, max_depth=max_depth)
    result._update_importance()
    result._update_structure_metadata()
    return result
