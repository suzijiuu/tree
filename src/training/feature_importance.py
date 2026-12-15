"""Metric split-gain importance and held-out permutation."""
from __future__ import annotations
import csv
import numpy as np
from common.metric_forest import output_path
from data.data_io import save_json
from evaluation.metrics import evaluate_codes


def export_importance(model, x, y, names, groups, run_dir, rule, threshold,
                      max_pairs=256, repeats=3, seed=2026, backend='auto', block_rows=128):
    if max_pairs < 2 or repeats < 1:
        raise ValueError('Importance needs >=2 validation pairs and >=1 repeat')
    weights = model.feature_importances_
    method = model.metadata.get('feature_importance_method', 'gini_mdi')
    note = model.metadata.get('feature_importance_note', 'MDI is normalized impurity decrease, not a causal contribution; may favor high-cardinality features.')
    if len(names) != len(weights):
        raise ValueError('Feature schema does not match model')
    features = sorted([{'feature': name, 'index': i, 'importance': float(weights[i]),
                        'percent': float(100 * weights[i])} for i, name in enumerate(names)],
                      key=lambda row: -row['importance'])
    group_rows = sorted([{'feature': name, 'importance': float(weights[ids].sum()),
                          'percent': float(100 * weights[ids].sum()), 'dimensions': len(ids)}
                         for name, ids in groups.items()], key=lambda row: -row['importance'])
    rng = np.random.default_rng(seed)
    ids = np.sort(rng.choice(len(x), min(len(x), max_pairs), replace=False))
    original_x,original_y=x[ids].copy(),y[ids].copy()
    projection=getattr(model,'paired_projection',None)
    if projection is not None:
        x,y=model.prepare_features(original_x,'inflow'),model.prepare_features(original_y,'outflow')
    else:
        x,y=original_x,original_y
    baseline = evaluate_codes(model.encode(x, 'inflow', backend), model.encode(y, 'outflow', backend), rule, threshold, block_rows=block_rows)
    permutation = []
    for name, columns in groups.items():
        drops, tpr_drops, fpr_changes = [], [], []
        for _ in range(repeats):
            source_x,source_y=(original_x,original_y) if projection is not None and all(c<int(projection['raw_dim']) for c in columns) else (x,y)
            a,b=source_x.copy(),source_y.copy()
            a[:, columns] = source_x[rng.permutation(len(x))][:, columns]
            b[:, columns] = source_y[rng.permutation(len(y))][:, columns]
            result = evaluate_codes(model.encode(a, 'inflow', backend), model.encode(b, 'outflow', backend), rule, threshold, block_rows=block_rows)
            drops.append(baseline['tie_adjusted_recall_at_1'] - result['tie_adjusted_recall_at_1'])
            tpr_drops.append(baseline['tpr'] - result['tpr'])
            fpr_changes.append(result['fpr'] - baseline['fpr'])
        permutation.append({'feature': name, 'recall_at_1_drop_mean': float(np.mean(drops)),
                            'recall_at_1_drop_std': float(np.std(drops)),
                            'tpr_drop_mean': float(np.mean(tpr_drops)),
                            'fpr_increase_mean': float(np.mean(fpr_changes)), 'repeats': repeats})
    permutation.sort(key=lambda row: -row['recall_at_1_drop_mean'])
    report = {'importance_method': method, 'features': features, 'groups': group_rows, 'mdi_features': features, 'mdi_groups': group_rows, 'permutation_groups': permutation,
              'permutation_split': 'validation', 'permutation_pairs': len(ids),
              'validation_subset_indices': ids.tolist(), 'seed': seed, 'baseline': baseline,
              'notes': [note,
                        'With projection, original-feature permutations recompute derived coordinates; derived-feature groups permute model-space coordinates only.',
                        'Permutation shuffles inflow/outflow independently; sequence channels are permuted as complete groups.',
                        'Positive recall drop means useful on this validation subset; negative values are retained.',
                        'Correlated features can share or mask importance. Group sums favor groups with many dimensions.',
                        'Threshold stays fixed at full validation calibration; no threshold reselection on permutations.']}
    save_json(run_dir / 'feature_importance.json', report)
    for filename, rows in [('feature_importance.csv', features), ('feature_importance_groups.csv', group_rows),
                           ('permutation_importance.csv', permutation)]:
        with output_path(run_dir / filename).open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_markdown(report, run_dir)
    return report


def write_markdown(report, run_dir):
    """Readable grouped view of the same machine-readable report."""
    mdi = {row['feature']: row['percent'] for row in report['mdi_groups']}
    baseline = report['baseline']
    metric_gain = report.get('importance_method') == 'metric_split_gain'
    label = '节点损失下降占比' if metric_gain else 'MDI 占比'
    description = ('节点联合损失下降按两侧各分配一半，包含初始化与困难负样本阶段；不是Gini重要性或因果贡献。'
                   if metric_gain else 'MDI 是不纯度下降占比，不是因果贡献。')
    lines = ['# 特征贡献度', '',
             f"置换数据：验证集 {report['permutation_pairs']} 对连接；并列均分 Recall@1 基线 {baseline['tie_adjusted_recall_at_1']:.2%}。",
             '阈值沿用完整验证集标定值；置换前后均不重新标定。', '',
             '按置换后的 Recall@1 下降量排序；正数表示该验证子集上有帮助，负数保留。下降量使用百分点。', '',
             f'| 特征/特征组 | {label} | Recall@1 下降（百分点） | 重复标准差（百分点） |',
             '| --- | ---: | ---: | ---: |']
    for row in report['permutation_groups']:
        lines.append(f"| {row['feature']} | {mdi[row['feature']]:.3f}% | "
                     f"{100*row['recall_at_1_drop_mean']:.3f} | {100*row['recall_at_1_drop_std']:.3f} |")
    lines += ['', description, '各特征组维度见同目录feature_importance.json；组大小影响重要性求和。',
              '置换结果受验证子集规模和相关特征影响；完整逐维排名、TPR/FPR 变化见同目录 CSV/JSON。', '']
    output_path(run_dir / 'feature_importance.md').write_text('\n'.join(lines), encoding='utf-8')
