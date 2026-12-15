"""Per-round validation artifacts for long, validation-selected training runs."""
from __future__ import annotations
import csv
from pathlib import Path


def export_rounds(run_dir, history, best_round, requested_rounds=20):
    rows = []
    for r in history:
        v = r['validation']
        row = dict(round=r['round'], selected_best=r['round'] == best_round,
                   tpr=v['tpr'], fpr=v['fpr'], precision=v['precision'], threshold=v['threshold'],
                   recall_at_1=v['tie_adjusted_recall_at_1'], **r.get('round_measurements', {}))
        for p in v.get('operating_points', []):
            for key in ('tpr', 'fpr', 'threshold'):
                row[f'{key}_at_fpr_{p["target_fpr"]:g}'] = p[key]
        rows.append(row)
    path = Path(run_dir)
    with (path/'round_results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines = ['# 单森林训练：逐轮验证', '',
             f'有效配置见config.json；第0轮为初始化完成，之后为主训练第1—{requested_rounds}轮。',
             '仅使用验证集TPR@目标FPR选模型；并列时保留较早轮次。',
             'TPR/实际FPR是每轮分别在验证集标定阈值后的结果。速度使用同一验证集、同一后端；编码时间为入口和出口两侧合计，匹配计时包含完整验证指标计算。', '',
             f'已完成主训练轮次：{history[-1]["round"]}/{requested_rounds}；当前最佳：第{best_round}轮。', '',
             '| 轮次 | TPR@目标FPR | 实际FPR | Recall@1 | 位数 | 字节/流 | 本轮训练秒 | 编码秒 | 匹配及指标秒 |',
             '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        label = str(row['round']) + (' ★' if row['selected_best'] else '')
        lines.append(f"| {label} | {row['tpr']:.3%} | {row['fpr']:.5%} | {row['recall_at_1']:.3%} | {row['hash_bits']} | {row['code_bytes_per_flow']} | {row['round_training_seconds']:.3f} | {row['encoding_seconds']:.3f} | {row['matching_and_metrics_seconds']:.3f} |")
    lines += ['', f'每轮完整检查点：`checkpoints/round_000.npz`至`round_{history[-1]["round"]:03d}.npz`。`best.npz`按验证分数选择，`last.npz`为当前最后一轮。',
              '第0轮训练耗时包含投影拟合与初始化；后续各轮训练计时排除上一轮验证和保存文件耗时。码长可能随叶子增长增加，树数由配置固定。', '']
    (path/'RESULTS.md').write_text('\n'.join(lines))
