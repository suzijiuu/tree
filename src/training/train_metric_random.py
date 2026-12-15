"""Concatenated one-hot leaf hashes with cross-side retrieval metric loss."""
from __future__ import annotations
import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import numpy as np
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.data_io import BUNDLED_PROCESSOR, DEFAULT_DATA, DEFAULT_SOURCE, DEFAULT_SPLIT, load_pairs, processor_path, read_splits, save_json, select_names
from common.metric_forest import ROOT, output_path
from model.leaf_forest import LeafForestConfig, LeafHashForest
from model.pruning import active_indices, retain, truncate
from data.flow_features import feature_schema
from training.feature_importance import export_importance
from evaluation.metrics import evaluate_codes
from common.configuration import add_config_argument, parse_configured, effective_config
from training.round_reporting import export_rounds
from training.early_stopping import ValidationPatience
from common.run_layout import create_training_directory
LOSS_FIELDS = ('positive_weight', 'retrieval_weight', 'retrieval_temperature', 'symmetric_loss')
TRAIN_MAPPING = {**{key: ('loss' if key in LOSS_FIELDS else 'forest', key) for key in LeafForestConfig.__dataclass_fields__}, **{key: ('data', key) for key in ('source_root', 'raw_dir', 'split_dir')}, **{key: ('training', key) for key in ('run_dir', 'initial_checkpoint', 'limit_train', 'limit_val', 'preprocessing_workers', 'validation_seed', 'recover_depth3')}, **{key: ('validation', key) for key in ('target_fpr', 'block_rows', 'report_target_fprs')}, **{f'importance_{key}': ('importance', key) for key in ('pairs', 'repeats', 'seed', 'block_rows')}}

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_config_argument(p)
    path_keys = {'source_root', 'raw_dir', 'split_dir', 'run_dir', 'initial_checkpoint'}
    float_keys = {'target_fpr'}
    defaults = LeafForestConfig()
    for name in TRAIN_MAPPING:
        flag = '--' + name.replace('_', '-')
        if name in path_keys:
            p.add_argument(flag, type=Path)
        elif name == 'recover_depth3':
            p.add_argument(flag, action=argparse.BooleanOptionalAction,
                           help='remove constant tree pairs, prune to depth 3, and warm-start recovery')
        elif name == 'report_target_fprs':
            p.add_argument(flag, type=float, nargs='+')
        elif name in LeafForestConfig.__dataclass_fields__:
            value = getattr(defaults, name)
            if isinstance(value, bool):
                p.add_argument(flag, action=argparse.BooleanOptionalAction)
            elif isinstance(value, str):
                p.add_argument(flag, type=str)
            elif isinstance(value, float):
                p.add_argument(flag, type=float)
            else:
                p.add_argument(flag, type=int)
        else:
            p.add_argument(flag, type=float if name in float_keys else int)
    return parse_configured(p, TRAIN_MAPPING, argv)

def main():
    args = parse_args()
    if processor_path(args.source_root) == BUNDLED_PROCESSOR:
        args.source_root = DEFAULT_SOURCE
    if not 0 <= args.target_fpr <= 1 or args.block_rows < 1 or args.importance_pairs < 2 or (args.importance_repeats < 1):
        raise ValueError('Invalid evaluation/importance settings')
    config = effective_config(args, TRAIN_MAPPING)
    if args.retrieval_weight <= 0:
        raise ValueError('retrieval_softmax requires positive retrieval_weight')
    kwargs = {}
    for key in LeafForestConfig.__dataclass_fields__:
        value = getattr(args, key)
        if value is not None:
            if key in ('max_depth', 'bootstrap_samples', 'node_max_leaf_nodes') and value == 0:
                value = None
        kwargs[key] = value
    cfg = LeafForestConfig(**kwargs)
    splits, groups = read_splits(args.split_dir)
    train_names = select_names(splits['train'], args.limit_train, cfg.seed)
    val_names = select_names(splits['val'], args.limit_val, args.validation_seed)
    if min(len(train_names), len(val_names)) < 2:
        raise ValueError('At least two train and validation pairs required')
    run_dir = output_path(args.run_dir or ROOT / 'runs' / datetime.now().strftime('rf_%Y%m%d_%H%M%S_%f'))
    create_training_directory(run_dir)

    def log(message):
        write_log(run_dir, message)
    log(f'algorithm=joint metric nodes / one-hot retrieval softmax; train={len(train_names)} val={len(val_names)}')
    config['forest'] = {key: value for key, value in asdict(cfg).items() if key not in LOSS_FIELDS}
    config['loss'] = {key: getattr(cfg, key) for key in LOSS_FIELDS}
    config['training']['run_dir'] = str(run_dir)
    save_json(run_dir / 'config.json', config)
    start = time.perf_counter()
    x, y, digest = load_pairs(args.raw_dir, train_names, config['preprocessing'], args.source_root, lambda done, total: log(f'train preprocessing {done}/{total}'), workers=args.preprocessing_workers)
    vx, vy, val_digest = load_pairs(args.raw_dir, val_names, config['preprocessing'], args.source_root, lambda done, total: log(f'val preprocessing {done}/{total}'), workers=args.preprocessing_workers)
    if digest != val_digest:
        raise ValueError('Reference processor changed during preprocessing')
    preprocessing_seconds = time.perf_counter() - start
    names, feature_groups = feature_schema(config['preprocessing'])
    model = LeafHashForest.load(args.initial_checkpoint) if args.initial_checkpoint else LeafHashForest(cfg)
    if args.initial_checkpoint:
        if model.metadata.get('preprocessing') != config['preprocessing'] or model.metadata.get('processor_sha256') != digest:
            raise ValueError('Initial checkpoint preprocessing differs from selected data')
        if model.config.n_estimators != cfg.n_estimators or model.config.paired_projection_dimensions != cfg.paired_projection_dimensions:
            raise ValueError('Initial checkpoint forest/projection dimensions differ from config')
        model.config = cfg
        log(f'initial_checkpoint={args.initial_checkpoint}')
    model.metadata = {**model.metadata, 'preprocessing': config['preprocessing'], 'processor_sha256': digest, 'source_root': str(args.source_root.resolve()), 'raw_dir': str(args.raw_dir.resolve()), 'split_dir': str(args.split_dir.resolve()), 'train_names': train_names, 'val_names': val_names, 'split_groups': groups, 'feature_names': model.metadata['feature_names'] if args.initial_checkpoint else names, 'feature_groups': model.metadata['feature_groups'] if args.initial_checkpoint else feature_groups}
    if args.initial_checkpoint:
        model.metadata['initial_checkpoint'] = str(args.initial_checkpoint.resolve())
    train_data, val_data = (x, y), (vx, vy)
    if args.recover_depth3:
        recover_depth3(model, train_data, val_data, args, config, run_dir, preprocessing_seconds)
    else:
        train_stage(model, train_data, val_data, args, config, run_dir, preprocessing_seconds)


def write_log(run_dir, message):
    print(message, flush=True)
    with (run_dir / 'train.log').open('a') as handle:
        handle.write(message + '\n')


def stage_config(config, model, directory, initial_checkpoint):
    return {**config,
            'forest': {key: value for key, value in asdict(model.config).items() if key not in LOSS_FIELDS},
            'training': {**config['training'], 'run_dir': str(directory),
                         'initial_checkpoint': initial_checkpoint, 'recover_depth3': False}}


def recover_depth3(model, train_data, val_data, args, config, run_dir, preprocessing_seconds):
    original_dir = run_dir / 'original'
    recovered_dir = run_dir / 'depth3_recovered'
    original_dir.mkdir()
    original_config = stage_config(config, model, original_dir, config['training']['initial_checkpoint'])
    save_json(original_dir / 'config.json', original_config)
    stage = 'original'

    def update_status(status, **details):
        save_json(run_dir / 'status.json', dict(status=status, stage=stage, test_evaluated=False, **details))

    try:
        update_status('training')
        write_log(run_dir, f'Training original forest: {original_dir}')
        train_stage(model, train_data, val_data, args, original_config, original_dir,
                    preprocessing_seconds, compute_importance=False)

        stage = 'pruning'
        update_status('pruning')
        source_checkpoint = original_dir / 'best.npz'
        original = LeafHashForest.load(source_checkpoint)
        indices = active_indices(original)
        active = set(indices)
        pruning = dict(source_checkpoint=str(source_checkpoint),
                       source_best_round=original.metadata['completed_metric_rounds'],
                       source_tree_pairs=len(original.inflow),
                       removed_constant_tree_indices=[i for i in range(len(original.inflow)) if i not in active],
                       retained_tree_pairs=len(indices), max_depth=3)
        save_json(run_dir / 'pruning.json', pruning)
        recovered = truncate(retain(original, indices), pruning['max_depth'])
        initial_checkpoint = recovered_dir / 'initial.npz'
        recovered.metadata.update(depth3_pruning=pruning, initial_checkpoint=str(initial_checkpoint))
        recovered_dir.mkdir()
        recovered_config = stage_config(config, recovered, recovered_dir, str(initial_checkpoint))
        save_json(recovered_dir / 'config.json', recovered_config)

        stage = 'depth3_recovered'
        update_status('training')
        write_log(run_dir, f'Recovering depth 3 after removing {len(original.inflow) - len(indices)} '
                  f'constant pairs: {recovered_dir}')
        result = train_stage(recovered, train_data, val_data, args, recovered_config, recovered_dir,
                             preprocessing_seconds, save_initial=True)
        for artifact in recovered_dir.iterdir():
            if artifact.name not in {'best.npz', 'config.json', 'initial.npz', 'status.json', 'train.log'}:
                (run_dir / artifact.name).symlink_to(artifact.relative_to(run_dir), target_is_directory=artifact.is_dir())
        (run_dir / 'best.npz').symlink_to(Path(recovered_dir.name) / 'best.npz')
        save_json(run_dir / 'status.json', {**result, 'stage': stage})
        write_log(run_dir, f'Published recovered checkpoint: {run_dir / "best.npz"}')
    except Exception as error:
        update_status('failed', error=str(error))
        raise


def train_stage(model, train_data, val_data, args, config, run_dir, preprocessing_seconds,
                *, compute_importance=True, save_initial=False):
    x, y = train_data
    vx, vy = val_data
    cfg = model.config
    patience = ValidationPatience(config['training'].get('early_stopping_patience', 0))
    early_stopped = False

    def log(message):
        write_log(run_dir, message)

    start = time.perf_counter()
    history, best_selection, best_round = ([], None, None)
    round_started = time.perf_counter()

    def validate(current, status):
        nonlocal best_selection, best_round, round_started, early_stopped
        before_encoding = time.perf_counter()
        wi, wo = (current.encode(vx, 'inflow', 'auto'), current.encode(vy, 'outflow', 'auto'))
        before_matching = time.perf_counter()
        validation = evaluate_codes(wi, wo, 'top2margin', target_fpr=args.target_fpr, block_rows=args.block_rows, report_target_fprs=args.report_target_fprs)
        after_matching = time.perf_counter()
        current.metadata['validation'] = validation
        current.metadata['completed_metric_rounds'] = status['round']
        if save_initial and status['round'] == 0:
            current.save(run_dir / 'initial.npz')
        current.save(run_dir / 'last.npz')
        record = dict(status, validation=validation)
        if config['training'].get('save_round_checkpoints', False):
            checkpoint = run_dir / 'checkpoints' / f"round_{status['round']:03d}.npz"
            current.save(checkpoint)
            record['checkpoint'] = str(checkpoint)
            record['round_measurements'] = dict(hash_bits=int(wi.n_bits), code_bytes_per_flow=int(wi.shape[1]), trees_per_side=len(current.inflow), mean_depth=float(np.mean([int(t['depth']) for t in current.inflow + current.outflow])), round_training_seconds=before_encoding - round_started, encoding_seconds=before_matching - before_encoding, matching_and_metrics_seconds=after_matching - before_matching)
        history.append(record)
        save_json(run_dir / 'history.json', history)
        selection = (validation['tpr'],)
        if best_selection is None or selection > best_selection:
            best_selection = selection
            best_round = status['round']
            current.save(run_dir / 'best.npz')
            save_json(run_dir / 'best_validation.json', record)
        early_stopped = patience.update(selection, status['round'])
        if config['training'].get('save_round_checkpoints', False):
            export_rounds(run_dir, history, best_round, cfg.metric_rounds)
            save_json(run_dir / 'status.json', dict(status='training', completed_round=status['round'], requested_rounds=cfg.metric_rounds, best_round=best_round, best_selection=list(best_selection), test_evaluated=False))
            points = ' '.join((f"TPR@{p['target_fpr']:g}={p['tpr']:.3%}" for p in validation['operating_points']))
            log(f"ROUND {status['round']:02d}/{cfg.metric_rounds} {points} R1={validation['tie_adjusted_recall_at_1']:.3%} bits={wi.n_bits} encode={before_matching - before_encoding:.3f}s match={after_matching - before_matching:.3f}s best={best_round}")
        log('metric_round=' + json.dumps(record))
        if early_stopped:
            log(f'EARLY STOP: {patience.stale_rounds} consecutive rounds without validation improvement; best={best_round}')
        round_started = time.perf_counter()
        return False if early_stopped else None
    model.fit(x, y, progress=lambda i, total, depth, leaves: log(f'tree={i}/{total} depth={depth} leaves={leaves}'), metric_callback=validate)
    training_seconds = time.perf_counter() - start
    final_status = dict(status='early_stopped' if early_stopped else 'complete', completed_round=history[-1]['round'], requested_rounds=cfg.metric_rounds, best_round=best_round, early_stopping_patience=patience.patience, stale_rounds=patience.stale_rounds, test_evaluated=False)
    if compute_importance:
        summarize_stage(run_dir, x, vx, vy, args, config, cfg, history, final_status,
                        preprocessing_seconds, training_seconds)
    save_json(run_dir / 'status.json', final_status)
    if config['training'].get('save_round_checkpoints', False):
        with (run_dir / 'RESULTS.md').open('a') as handle:
            handle.write(f"\n训练状态：{final_status['status']}；完成{history[-1]['round']}/{cfg.metric_rounds}轮；早停耐心值={patience.patience}；连续未提升轮数={patience.stale_rounds}。\n")
    log(f'Complete: {run_dir}')
    return final_status


def summarize_stage(run_dir, x, vx, vy, args, config, cfg, history, final_status,
                    preprocessing_seconds, training_seconds):
    def log(message):
        write_log(run_dir, message)

    early_stopped = final_status['status'] == 'early_stopped'
    early_stopping_patience = final_status['early_stopping_patience']
    model = LeafHashForest.load(run_dir / 'best.npz')
    validation = model.metadata['validation']
    names, feature_groups = feature_schema(config['preprocessing'])
    names = model.metadata.get('feature_names', names)
    feature_groups = model.metadata.get('feature_groups', feature_groups)
    wi = model.encode(vx, 'inflow', 'auto')
    log('Computing validation permutation importance...')
    start = time.perf_counter()
    report = export_importance(model, vx, vy, names, feature_groups, run_dir, 'top2margin', validation['threshold'], args.importance_pairs, args.importance_repeats, args.importance_seed, 'auto', args.importance_block_rows)
    summary = {'best_checkpoint': str(run_dir / 'best.npz'), 'train_pairs': len(x), 'validation_pairs': len(vx), 'best_metric_round': model.metadata['completed_metric_rounds'], 'training_method': 'joint_metric', 'forest_initialization': 'constant', 'aligned_initializer': model.metadata.get('aligned_initializer'), 'loss_distance_scale': 2 * (cfg.loss_distance_reference_trees / cfg.n_estimators if cfg.loss_distance_reference_trees else 1.0), 'feature_importance_method': model.metadata.get('feature_importance_method', 'gini_mdi'), 'guard_review_improved_choices_in_best': sum((e.get('guard_gain_over_first', 0.0) > 0 for e in model.metadata.get('node_split_trace', []))), 'guard_review_gain_over_first_in_best': float(sum((e.get('guard_gain_over_first', 0.0) for e in model.metadata.get('node_split_trace', [])))), 'accepted_gradient_fitted_splits_in_best': sum((e.get('proposal_source') == 'metric_gradient_threshold' for e in model.metadata.get('node_split_trace', []))), 'accepted_gradient_splits_in_best': sum((e.get('proposal_source', '').startswith('metric_gradient') for e in model.metadata.get('node_split_trace', []))), 'accepted_node_splits_in_best': len(model.metadata.get('node_split_trace', [])), 'metric_rounds_completed': history[-1]['round'], 'metric_rounds_requested': cfg.metric_rounds, 'early_stopped': early_stopped, 'early_stopping_patience': early_stopping_patience, 'input_features': len(names), 'raw_input_features': len(feature_schema(config['preprocessing'])[0]), 'paired_projection': model.metadata.get('paired_projection'), 'trees_per_side': cfg.n_estimators, 'total_trees': 2 * cfg.n_estimators, 'tree_depths': model.metadata['tree_depths'], 'mean_depth': float(np.mean(model.metadata['tree_depths'])), 'constant_trees_per_side': int(sum((t['depth'] == 0 for t in model.inflow))), 'active_trees_per_side': int(sum((t['depth'] > 0 for t in model.inflow))), 'active_hamming_upper_bound': int(2 * sum((t['depth'] > 0 for t in model.inflow))), 'loss_parameters': model.metadata.get('loss_parameters', {}), 'objective_mode': model.metadata.get('objective_mode'), 'initialization_digest': model.metadata.get('initialization_digest'), 'metric_guard_digest': model.metadata.get('metric_guard_digest'), 'sampling_scheme': model.metadata.get('sampling_scheme'), 'negative_batch_mode': 'per_anchor_bank', 'bank_hard_negatives': cfg.bank_hard_negatives, 'bank_random_negatives': cfg.bank_random_negatives, 'hash_bits': model.metadata.get('hash_bits'), 'maximum_hamming_distance': model.metadata.get('maximum_hamming_distance'), 'code_bytes_per_flow': int(wi.nbytes // len(wi)), 'validation': validation, 'preprocessing_seconds': preprocessing_seconds, 'training_seconds': training_seconds, 'importance_seconds': time.perf_counter() - start, 'importance_report': str(run_dir / 'feature_importance.json')}
    save_json(run_dir / 'summary.json', summary)
    log('Top feature groups: ' + json.dumps(report['mdi_groups'][:10]))
    log('Top permutation groups: ' + json.dumps(report['permutation_groups'][:10]))
if __name__ == '__main__':
    main()
