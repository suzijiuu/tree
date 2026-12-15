"""Jointly trained paired one-hot forests with train-only PCA/CCA features."""
from __future__ import annotations
import json
from dataclasses import asdict, dataclass
import numpy as np
from common.metric_forest import output_path
from training.leaf_metric import LeafRetrievalObjective, retrieval_improves
from encoding.hash_codes import HASH_ENCODINGS, pack_leaf_id3, pack_leaf_one_hot

@dataclass
class LeafForestConfig:
    n_estimators: int = 256
    max_depth: int | None = None
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    bootstrap_samples: int | None = 2048
    n_jobs: int = 2
    seed: int = 2026
    metric_rounds: int = 20
    metric_candidates: int = 2
    metric_pairs: int = 2048
    guard_pairs: int = 4096
    batch_size: int = 128
    positive_weight: float = 0.0003
    retrieval_weight: float = 1.0
    retrieval_temperature: float = 4.0
    bank_hard_negatives: int = 32
    bank_random_negatives: int = 32
    bank_block_rows: int = 64
    guard_probe_pairs: int = 128
    symmetric_loss: bool = True
    metric_seed: int = 2030
    shuffle_tree_order: bool = True
    min_gain: float = 1e-05
    node_initialization_rounds: int = 1
    node_pairs: int = 512
    node_candidate_features: int = 16
    node_candidate_thresholds: int = 6
    node_pair_candidates: int = 48
    node_split_rule: str = 'side_specific'
    linear_algebra_threads: int = 2
    loss_distance_reference_trees: int = 128
    paired_projection_dimensions: int = 32
    paired_projection_pca_dimensions: int = 256
    paired_projection_ridge: float = 0.1
    paired_projection_clip: float = 20.0
    paired_projection_seed: int = 2031
    node_projection_feature_fraction: float = 0.25
    node_gradient_pair_candidates: int = 16
    node_gradient_route_targets: int = 4
    node_gradient_route_features: int = 64
    node_guided_pair_fraction: float = 0.75
    node_shared_feature_fraction: float = 0.5
    node_small_group_fraction: float = 0.25
    node_small_group_max_size: int = 1
    node_route_targets: int = 8
    node_route_features: int = 64
    node_constant_candidates: int = 2
    stable_initialization: bool = True
    node_leaf_candidates: int = 2
    node_splits_per_visit: int = 2
    node_guard_candidates: int = 8
    node_guard_fitted_candidates: int = 4
    node_guard_selection: str = 'best_guard'
    node_min_child_fraction: float = 0.1
    node_min_pair_agreement: float = 0.6
    node_min_paired_samples: int = 4
    node_max_leaf_nodes: int | None = 32

    def __post_init__(self):
        for key in ('n_estimators', 'n_jobs', 'linear_algebra_threads', 'metric_candidates', 'node_candidate_features', 'node_candidate_thresholds', 'node_pair_candidates', 'node_leaf_candidates', 'node_splits_per_visit', 'node_guard_candidates', 'node_small_group_max_size', 'node_route_features', 'node_gradient_route_features', 'bank_block_rows'):
            if getattr(self, key) < 1:
                raise ValueError(key + ' must be positive')
        for key in ('metric_pairs', 'guard_pairs', 'batch_size', 'node_pairs', 'node_min_paired_samples'):
            if getattr(self, key) < 2:
                raise ValueError(key + ' must be at least two')
        if self.metric_rounds < 0 or self.node_initialization_rounds < 0:
            raise ValueError('Round counts must be nonnegative')
        if self.max_depth is not None and self.max_depth < 1:
            raise ValueError('Invalid max_depth')
        if self.bootstrap_samples is not None and self.bootstrap_samples < 2:
            raise ValueError('Invalid bootstrap_samples')
        if self.min_samples_leaf < 1 or self.min_samples_split < 2:
            raise ValueError('Invalid minimum samples')
        for key in ('positive_weight', 'min_gain'):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError('Invalid ' + key)
        if not np.isfinite(self.retrieval_weight) or self.retrieval_weight <= 0 or (not np.isfinite(self.retrieval_temperature)) or (self.retrieval_temperature <= 0):
            raise ValueError('Retrieval weight/temperature must be positive')
        for key in ('node_guided_pair_fraction', 'node_shared_feature_fraction', 'node_small_group_fraction', 'node_projection_feature_fraction', 'node_min_pair_agreement'):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError('Invalid ' + key)
        if not 0 <= self.node_min_child_fraction < 0.5:
            raise ValueError('Invalid child fraction')
        for key in ('node_gradient_pair_candidates', 'node_gradient_route_targets', 'node_route_targets', 'node_constant_candidates', 'node_guard_fitted_candidates', 'guard_probe_pairs', 'bank_random_negatives', 'loss_distance_reference_trees'):
            if getattr(self, key) < 0:
                raise ValueError('Invalid ' + key)
        if self.bank_hard_negatives < 1:
            raise ValueError('Need hard negative candidates')
        if self.node_guard_selection not in ('first_improving', 'best_guard'):
            raise ValueError('Invalid guard selection')
        if self.node_split_rule not in ('side_specific', 'shared'):
            raise ValueError('node_split_rule must be side_specific or shared')
        if self.node_max_leaf_nodes is not None and self.node_max_leaf_nodes < 2:
            raise ValueError('Invalid leaf budget')
        if self.paired_projection_dimensions < 0 or self.paired_projection_pca_dimensions < max(1, self.paired_projection_dimensions):
            raise ValueError('Invalid PCA/CCA dimensions')
        if self.paired_projection_ridge <= 0 or self.paired_projection_clip <= 0:
            raise ValueError('Invalid CCA regularization')

class LeafHashForest:

    def __init__(self, config=None):
        self.config = config or LeafForestConfig()
        self.metadata = {}
        self.inflow, self.outflow = ([], [])
        self.input_dim = None
        self.feature_importances_ = None
        self.paired_projection = None

    def _input(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2 or (self.input_dim is not None and x.shape[1] != self.input_dim) or (not np.isfinite(x).all()):
            raise ValueError('Expected finite [flows, input_dim] features')
        return x

    @staticmethod
    def _raw_leaves(x, tree):
        nodes = np.zeros(len(x), dtype=np.int32)
        while True:
            active = np.flatnonzero(tree['children_left'][nodes] >= 0)
            if not len(active):
                return nodes
            ids = nodes[active]
            left = x[active, tree['feature'][ids]] <= tree['threshold'][ids]
            if 'flip' in tree:
                left = left ^ tree['flip'][ids].astype(bool)
            nodes[active] = np.where(left, tree['children_left'][ids], tree['children_right'][ids])

    @classmethod
    def _apply_tree(cls, x, tree):
        nodes = cls._raw_leaves(x, tree)
        return tree['leaf_code'][nodes] if 'leaf_code' in tree else nodes

    @staticmethod
    def _number_leaves(tree):
        leaves, stack = ([], [0])
        while stack:
            node = stack.pop()
            if tree['children_left'][node] < 0:
                leaves.append(node)
            else:
                stack.append(int(tree['children_right'][node]))
                stack.append(int(tree['children_left'][node]))
        codes = np.full(len(tree['feature']), -1, dtype=np.int32)
        codes[leaves] = np.arange(len(leaves), dtype=np.int32)
        tree['leaf_code'] = codes

    def _hash_layout(self):
        widths = [max(int(np.sum(ti['children_left'] < 0)), int(np.sum(to['children_left'] < 0))) for ti, to in zip(self.inflow, self.outflow)]
        offsets = np.r_[0, np.cumsum(widths)].astype(np.int64).tolist()
        return (widths, offsets)

    def _update_importance(self):

        def mean_importance(trees):
            weights = [t['importance'] for t in trees if t['importance'].sum() > 0]
            value = np.mean(weights, axis=0) if weights else np.zeros(self.input_dim)
            return value / value.sum() if value.sum() else value
        self.feature_importances_inflow_ = mean_importance(self.inflow)
        self.feature_importances_outflow_ = mean_importance(self.outflow)
        self.feature_importances_ = mean_importance(self.inflow + self.outflow)

    def _update_structure_metadata(self):
        self.metadata['tree_depths'] = [int(t['depth']) for t in self.inflow + self.outflow]
        self.metadata['tree_leaf_counts'] = [int(np.sum(t['children_left'] < 0)) for t in self.inflow + self.outflow]
        self.metadata['inflow_tree_depths'] = [int(t['depth']) for t in self.inflow]
        self.metadata['outflow_tree_depths'] = [int(t['depth']) for t in self.outflow]
        widths, offsets = self._hash_layout()
        self.metadata.update(tree_order=list(range(len(self.inflow))), leaf_block_sizes=widths, leaf_block_offsets=offsets, hash_bits=offsets[-1], maximum_hamming_distance=2 * len(self.inflow))

    def prepare_features(self, x, side, prepared=False):
        """Transform raw inputs; prepared=True explicitly identifies model-space inputs.

        Distinct model-space widths are also accepted for legacy callers. When
        raw and projected widths coincide, callers must mark prepared inputs.
        """
        if self.paired_projection is None:
            return np.asarray(x, dtype=np.float32)
        from model.paired_projection import project_paired_features, projection_width
        a = np.asarray(x, dtype=np.float32)
        if prepared:
            return a
        raw = int(self.paired_projection['raw_dim'])
        if a.ndim != 2:
            raise ValueError('Expected 2D flow inputs')
        if a.shape[1] == raw:
            projected = project_paired_features(a, side, self.paired_projection)
            return np.concatenate((a, projected), axis=1)
        if a.shape[1] != raw + projection_width(self.paired_projection):
            raise ValueError('Input does not match original or augmented feature schema')
        return a

    def fit(self, x, y, progress=None, metric_callback=None):
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=self.config.linear_algebra_threads, user_api='blas'):
            return self._fit_impl(x, y, progress, metric_callback)

    def _fit_impl(self, x, y, progress=None, metric_callback=None):
        if self.paired_projection is not None:
            x, y = (self.prepare_features(x, 'inflow'), self.prepare_features(y, 'outflow'))
        elif self.config.paired_projection_dimensions:
            from model.paired_projection import fit_paired_projection
            self.paired_projection = fit_paired_projection(x, y, self.config.paired_projection_dimensions, self.config.paired_projection_pca_dimensions, self.config.paired_projection_ridge, self.config.paired_projection_clip, self.config.paired_projection_seed)
            raw = int(self.paired_projection['raw_dim'])
            k = len(self.paired_projection['correlations'])
            names = self.metadata.get('feature_names', [f'input[{i}]' for i in range(raw)])[:raw]
            group = 'paired_canonical'
            offset = raw
            self.metadata['feature_names'] = (names if offset else []) + [f'{group}[{i}]' for i in range(k)]
            groups = {name: [i for i in ids if i < raw] for name, ids in self.metadata.get('feature_groups', {}).items()}
            self.metadata['feature_groups'] = {name: ids for name, ids in groups.items() if ids} if offset else {}
            self.metadata['feature_groups'][group] = list(range(offset, offset + k))
            self.metadata['paired_projection'] = {'method': 'signed_log_standardized_pca_regularized_cca', 'append_raw': True, 'fit_split': 'train', 'raw_input_dim': raw, 'dimensions': k, 'regularized_correlations': self.paired_projection['correlations'].tolist()}
            x, y = (self.prepare_features(x, 'inflow'), self.prepare_features(y, 'outflow'))
        from training.joint_node_training import fit_joint_metric
        return fit_joint_metric(self, x, y, progress, metric_callback)

    def encode_leaf_ids(self, x, side='inflow', backend='auto', *, prepared=False):
        if side not in ('inflow', 'outflow') or backend not in ('auto', 'numpy'):
            raise ValueError('Leaf forests support auto/numpy; legacy native binary encoding is incompatible')
        x = self._input(self.prepare_features(x, side, prepared=prepared))
        trees = getattr(self, side)
        if not trees:
            raise ValueError('Forest has not been fitted')
        return np.column_stack([self._apply_tree(x, tree) for tree in trees]).astype(np.int32)

    def validate_hash_encoding(self, hash_encoding):
        """Check a requested evaluation encoding before loading flow features."""
        if hash_encoding not in HASH_ENCODINGS:
            raise ValueError(f'Unsupported hash encoding: {hash_encoding}')
        if hash_encoding == 'leaf_id3':
            widths, _ = self._hash_layout()
            max_leaves = max(widths, default=0)
            if max_leaves > 8:
                raise ValueError(f'leaf_id3 supports at most 8 leaves per tree; this checkpoint has '
                                 f'up to {max_leaves}. Use --hash-encoding leaf_one_hot.')

    def encode(self, x, side='inflow', backend='auto', *, prepared=False, hash_encoding='leaf_one_hot'):
        if hash_encoding not in HASH_ENCODINGS:
            raise ValueError(f'Unsupported hash encoding: {hash_encoding}')
        widths, _ = self._hash_layout()
        positions = self.encode_leaf_ids(x, side, backend, prepared=prepared)
        if hash_encoding == 'leaf_id3':
            return pack_leaf_id3(positions, widths)
        return pack_leaf_one_hot(positions, widths)

    def encode_bits(self, x, side='inflow', backend='auto'):
        """Return actual unpacked 0/1 hash rows, tree 0 first."""
        return self.encode(x, side, backend).to_bits()

    def save(self, path):
        self._update_structure_metadata()
        payload = {'format_version': 7, 'config': asdict(self.config), 'input_dim': self.input_dim, 'metadata': self.metadata, 'tree_count': len(self.inflow)}
        arrays = {f'{side}_{i}_{key}': value for side in ('inflow', 'outflow') for i, tree in enumerate(getattr(self, side)) for key, value in tree.items()}
        if self.paired_projection is not None:
            payload['paired_projection_keys'] = list(self.paired_projection)
            arrays.update({'paired_projection_' + key: value for key, value in self.paired_projection.items()})
        with output_path(path).open('wb') as handle:
            np.savez_compressed(handle, payload=np.array(json.dumps(payload)), feature_importances=self.feature_importances_, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            payload = json.loads(str(archive['payload']))
            if payload['format_version'] not in (6, 7):
                raise ValueError('Only one-hot forest checkpoints are supported')
            previous = payload['config']
            if previous.get('hash_encoding', 'leaf_one_hot') != 'leaf_one_hot':
                raise ValueError('Unsupported checkpoint encoding')
            active = {key: value for key, value in previous.items() if key in LeafForestConfig.__dataclass_fields__}
            model = cls(LeafForestConfig(**active))
            model.input_dim = payload['input_dim']
            model.metadata = payload['metadata']
            if 'paired_projection_keys' in payload:
                from model.paired_projection import validate_projection, projection_width
                model.paired_projection = {key: archive['paired_projection_' + key].copy() for key in payload['paired_projection_keys']}
                validate_projection(model.paired_projection)
                if model.input_dim != int(model.paired_projection['raw_dim']) + projection_width(model.paired_projection):
                    raise ValueError('Projection width mismatch')
            model.feature_importances_ = archive['feature_importances'].copy()
            for side in ('inflow', 'outflow'):
                for i in range(payload['tree_count']):
                    prefix = f'{side}_{i}_'
                    tree = {key: archive[prefix + key].copy() for key in ('feature', 'threshold', 'children_left', 'children_right', 'leaf_code', 'importance', 'depth', 'flip') if prefix + key in archive}
                    n = len(tree['feature'])
                    internal = tree['children_left'] >= 0
                    if any((tree[key].shape != (n,) for key in ('threshold', 'children_left', 'children_right', 'leaf_code', 'flip'))):
                        raise ValueError('Invalid tree arrays')
                    for key in ('children_left', 'children_right'):
                        child = tree[key][internal]
                        if np.any(child <= np.flatnonzero(internal)) or np.any(child >= n):
                            raise ValueError('Invalid tree topology')
                    if np.any(tree['feature'][internal] < 0) or np.any(tree['feature'][internal] >= model.input_dim) or (not np.isfinite(tree['threshold'][internal]).all()):
                        raise ValueError('Invalid node split')
                    if not np.array_equal(np.sort(tree['leaf_code'][~internal]), np.arange(np.sum(~internal))):
                        raise ValueError('Invalid leaf positions')
                    tree['depth'] = int(tree['depth'])
                    getattr(model, side).append(tree)
            for left, right in zip(model.inflow, model.outflow):
                for key in ('children_left', 'children_right', 'leaf_code'):
                    if not np.array_equal(left[key], right[key]):
                        raise ValueError('Paired topology differs')
            widths, offsets = model._hash_layout()
            if offsets != model.metadata.get('leaf_block_offsets'):
                raise ValueError('Saved code layout differs')
            model._update_importance()
            return model
