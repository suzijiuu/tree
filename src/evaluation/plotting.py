"""Exact measured ROC/PR curves and explicitly approximate reference overlays."""
from evaluation.matching_rules import threshold_counts
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter,NullLocator

def make_curve(positive, negative, reference, label, color, linestyle='-'):
    n = int(positive.sum())
    thresholds, tp, fp = threshold_counts(positive, negative, reference.get('association_rule', 'top2margin'))
    recall = tp / n
    fpr = fp / (n * (n - 1))
    precision = np.divide(tp, tp + fp, out=np.ones(len(tp), dtype=float), where=tp + fp > 0)
    current = int(np.flatnonzero(thresholds == reference['threshold'])[0])
    assert n == reference['pairs'] and int(tp[current]) == reference['tp'] and (int(fp[current]) == reference['fp'])
    assert np.isclose(recall[current], reference['tpr']) and np.isclose(fpr[current], reference['fpr'])
    expected_precision = precision[current] if tp[current] + fp[current] else 0.0
    assert np.isclose(expected_precision, reference['precision'])
    assert tp[0] == n and fp[0] == n * (n - 1) and (tp[-1] == 0) and (fp[-1] == 0)
    assert np.all(np.diff(tp) <= 0) and np.all(np.diff(fp) <= 0)
    return dict(thresholds=thresholds, tp=tp, fp=fp, recall=recall, fpr=fpr, precision=precision, current=current, label=label, color=color, linestyle=linestyle, reference=reference)

def smooth_path(ax, x, y):
    """Interpolate through every distinct input point, in displayed coordinates.

    Parametric interpolation retains repeated x (vertical sections); no upper
    envelope, averaging, point deletion by performance, or extrapolation is used.
    """
    x, y = (np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    transform = ax.xaxis.get_transform()
    u = transform.transform(x)
    limits = transform.transform(np.asarray(ax.get_xlim()))
    scale = limits[1] - limits[0]
    un = (u - limits[0]) / scale
    lengths = np.hypot(np.diff(un), np.diff(y))
    keep = np.r_[True, lengths > 0]
    x, y, u, un = (x[keep], y[keep], u[keep], un[keep])
    if len(x) < 2:
        return (x, y, x, y)
    t = np.r_[0.0, np.cumsum(np.hypot(np.diff(un), np.diff(y)))]
    t /= t[-1]
    fx, fy = (PchipInterpolator(t, u), PchipInterpolator(t, y))
    np.testing.assert_allclose(fx(t), u, atol=1e-12)
    np.testing.assert_allclose(fy(t), y, atol=1e-12)
    dense = np.unique(np.r_[np.linspace(0, 1, 2400), t])
    sx = transform.inverted().transform(fx(dense))
    sy = fy(dense)
    if np.any(sx < -1e-10) or np.any(sx > 1 + 1e-10) or np.any(sy < -1e-10) or np.any(sy > 1 + 1e-10):
        raise AssertionError('Interpolation overshot probability bounds')
    if np.all(np.diff(x) >= 0) and np.any(np.diff(sx) < -1e-10):
        raise AssertionError('Interpolation reversed monotone x')
    if np.all(np.diff(y) >= 0) and np.any(np.diff(sy) < -1e-10):
        raise AssertionError('Interpolation reversed monotone y')
    return (np.clip(sx, 0, 1), np.clip(sy, 0, 1), x, y)

def setup(ax, panel):
    ax.set_facecolor('#fafafa')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    if panel == 'pr':
        ax.set_xticks(np.linspace(0, 1, 6))
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        ax.set_xlabel('召回率')
        ax.set_ylabel('精确率')
    else:
        ax.set_xscale('symlog', linthresh=1e-08, linscale=0.35, base=10)
        ax.set_xticks([0] + [10.0 ** i for i in range(-7, 1)])
        ax.set_xticklabels(['0'] + [f'$10^{{{i}}}$' for i in range(-7, 1)])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel('FPR (log)')
        ax.set_ylabel('TPR')
    ax.grid(ls='--', alpha=0.35, lw=0.8)


def render_comparison(manifest_path):
    manifest_path=Path(manifest_path).resolve();manifest=json.loads(manifest_path.read_text())
    root=Path(__file__).resolve().parents[2];out=manifest_path.parent;curves=[];sources=[]
    import hashlib
    for spec in manifest['measured']:
        counts=Path(spec['counts']);result_path=Path(spec['result'])
        if not counts.is_absolute():counts=root/counts
        if not result_path.is_absolute():result_path=root/result_path
        result=json.loads(result_path.read_text())
        if result['pairs']!=manifest['pairs']:continue
        if result.get('test_names_sha256',manifest['test_names_sha256'])!=manifest['test_names_sha256']:continue
        with np.load(counts,allow_pickle=False) as z:
            if 'checkpoint_sha256' in z and 'checkpoint_sha256' in result:
                assert str(z['checkpoint_sha256'])==result['checkpoint_sha256']
            curve=make_curve(z['positive'],z['negative'],result,spec['label'],spec['color'],spec.get('linestyle','-'))
        curves.append(curve);sources.append(dict(**spec,counts_sha256=hashlib.sha256(counts.read_bytes()).hexdigest()))
    reference_path=manifest.get('reference_methods');anchors={'methods':{}}
    if reference_path:
        reference_path=Path(reference_path)
        if not reference_path.is_absolute():reference_path=root/reference_path
        anchors=json.loads(reference_path.read_text())
    plt.rcParams.update({'font.family':['Noto Serif CJK JP','DejaVu Sans'],'axes.unicode_minus':False,'font.size':11,'pdf.fonttype':42})
    for panel in ('roc','pr'):
        fig,ax=plt.subplots(figsize=(12.5,9.5));fig.subplots_adjust(left=.09,right=.98,bottom=.34,top=.88);setup(ax,panel);handles=[]
        for name,method in anchors['methods'].items():
            xy=np.asarray(method[panel]);sx,sy,px,py=smooth_path(ax,xy[:,0],xy[:,1])
            ax.plot(sx,sy,color=method['color'],lw=1.1,ls='--',alpha=.65)
            ax.plot(px,py,color=method['color'],ls='none',marker=method['marker'],ms=3)
            handles.append(Line2D([0],[0],color=method['color'],ls='--',marker=method['marker'],label=name+' †'))
        measured=[]
        for c in curves:
            x=c['fpr'][::-1] if panel=='roc' else c['recall'][::-1];y=c['recall'][::-1] if panel=='roc' else c['precision'][::-1]
            keep=np.r_[True,(np.diff(x)!=0)|(np.diff(y)!=0)]
            ax.plot(x[keep],y[keep],color=c['color'],lw=2,ls=c['linestyle'],zorder=5)
            measured.append(Line2D([0],[0],color=c['color'],lw=2,ls=c['linestyle'],label=c['label']))
            r=c['reference'];point=(r['fpr'],r['tpr']) if panel=='roc' else (r['tpr'],r['precision'])
            ax.scatter(*point,color=c['color'],s=60,marker='*',zorder=7)
        ax.set_title('ROC：TPR–FPR' if panel=='roc' else 'Precision–Recall',pad=12)
        fig.suptitle(manifest.get('title','opt验证最佳模型测试对比'),fontsize=15)
        fig.legend(handles=measured+handles,loc='lower center',bbox_to_anchor=(.5,.075),ncol=3,fontsize=8)
        fig.text(.5,.047,'† 为已有截图估读参考，协议未核实，仅作视觉参考；实测曲线不平滑。',ha='center',fontsize=9)
        fig.text(.5,.023,f"{manifest['pairs']:,}对流量；★沿用各模型验证阈值；测试结果不参与选模。",ha='center',fontsize=9)
        for ext in ('png','svg','pdf'):fig.savefig(out/f'{panel}_test_comparison.{ext}',dpi=210)
        plt.close(fig)
    (out/'plot_provenance.json').write_text(json.dumps(dict(measured=sources,reference_methods=list(anchors['methods']),reference_source=str(reference_path) if reference_path else None,reference_protocol_verified=False),ensure_ascii=False,indent=2)+'\n')
    return curves
