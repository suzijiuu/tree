"""Freeze current validation-best opt models, test them, and export ROC/PR."""
from pathlib import Path
import argparse,json,time,hashlib
import numpy as np
from threadpoolctl import threadpool_limits
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.data_io import read_splits,select_names,load_pairs
from model.leaf_forest import LeafHashForest
from evaluation.matching_rules import ASSOCIATION_RULES, count_codes, histogram_metrics, validation_threshold
from encoding.hash_codes import HASH_ENCODINGS
from common.configuration import load_config
from evaluation.plotting import make_curve,render_comparison
ROOT=Path(__file__).resolve().parents[2]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def load_features(meta,names,cache_dir=None):
    if cache_dir is not None:
        from data.feature_cache import read_cache
        cached=read_cache(cache_dir,meta,names)
        if cached is not None:return cached
    # Optional prevalidated caches accelerate repeat evaluations. Raw loading is
    # the complete fallback; no cache is necessary to reproduce the workflow.
    candidates=[ROOT/'runs/opt/test_comparison/count_300ms_test_cache.npz',
                ROOT/'runs/opt/pca256_tree_256(baseline)/test_comparison/count_300ms_test_cache.npz']
    for path in candidates:
        if path.exists():
            with np.load(path) as z:
                if str(z['preprocessing'])==json.dumps(meta['preprocessing'],sort_keys=True) and str(z['processor_sha256'])==meta['processor_sha256']:
                    lookup={str(v):i for i,v in enumerate(z['test_names'])};ids=[lookup[v] for v in names]
                    return z['test_in'][ids],z['test_out'][ids]
    legacy=ROOT/'data_cache/test_features_2428.npz';extra=ROOT/'runs/opt/pca256_tree_256(baseline)/test_round018_curves/test_added_features.npz'
    if legacy.exists() and extra.exists():
        expected=dict(meta['preprocessing']);expected.pop('interval_bytes',None)
        with np.load(legacy) as z:
            if str(z['preprocessing'])==json.dumps(expected,sort_keys=True) and str(z['processor_sha256'])==meta['processor_sha256']:
                lookup={str(v):i for i,v in enumerate(z['test_names'])};ids=[lookup[v] for v in names];x=z['test_in'][ids];y=z['test_out'][ids]
                with np.load(extra) as b:
                    if str(b['preprocessing'])==json.dumps(meta['preprocessing'],sort_keys=True):
                        lookup={str(v):i for i,v in enumerate(b['test_names'])};ids=[lookup[v] for v in names]
                        return np.concatenate([x,b['inflow_bytes'][ids]],axis=1),np.concatenate([y,b['outflow_bytes'][ids]],axis=1)
    x,y,digest=load_pairs(meta['raw_dir'],names,meta['preprocessing'],meta['source_root'],workers=4)
    if digest!=meta['processor_sha256']:raise ValueError('Processor differs from checkpoint')
    if cache_dir is not None:
        from data.feature_cache import write_cache
        write_cache(cache_dir,meta,names,x,y)
    return x,y


def load_comparisons():
    """Optional overlays: current config, or preserved per-model provenance."""
    path=ROOT/'configs/plot_comparisons.json'
    if path.exists():
        comparisons=json.loads(path.read_text())
    else:
        previous=ROOT/'runs/opt/pca256_tree_128/test_best_round018/plot_provenance.json'
        measured=[]
        if previous.exists():
            for entry in json.loads(previous.read_text())['measured'][1:]:
                measured.append({key:entry[key] for key in ('counts','result','label','color','linestyle') if key in entry})
        comparisons=dict(measured=measured,reference_methods=None)
    reference=comparisons.get('reference_methods')
    if not reference or not (ROOT/reference).exists():
        fallback=ROOT/'runs/opt/pca256_tree_256(baseline)/test_comparison/reference_anchors_recovered.json'
        comparisons['reference_methods']=str(fallback) if fallback.exists() else None
    return comparisons


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,default=ROOT/'runs/opt');p.add_argument('--output',type=Path)
    p.add_argument('--runs',nargs='+',help='Evaluate only these experiment folder names')
    p.add_argument('--feature-cache-dir',type=Path,help='Validated preprocessing cache directory')
    p.add_argument('--association-rule', choices=ASSOCIATION_RULES, default='top2margin')
    p.add_argument('--hash-encoding', choices=HASH_ENCODINGS,
                   default=load_config()['evaluation']['hash_encoding'],
                   help='Evaluation encoding (default: leaf_id3; use leaf_one_hot for trees with more than 8 leaves)')
    p.add_argument('--no-top2margin', dest='association_rule', action='store_const', const='distance', help='Bypass margin scoring; use raw Hamming distance')
    p.add_argument('--limit',type=int,default=0);p.add_argument('--matching-backend',choices=['cpu','deephashing'],default='deephashing');args=p.parse_args()
    run_root=args.run_root.resolve()
    if args.runs:
        missing=[name for name in args.runs if Path(name).name!=name or not (run_root/name/'best.npz').is_file()]
        if missing:raise ValueError(f'Unknown experiment names: {missing}')
    out=(args.output or run_root/('test_'+time.strftime('%Y%m%d_%H%M%S'))).resolve();out.mkdir(parents=True,exist_ok=False)
    specs={}
    for run in sorted(run_root.iterdir()):
        if not run.is_dir() or not (run/'best.npz').exists():continue
        if args.runs and run.name not in args.runs:continue
        # Copy the complete best file, then load only the immutable snapshot.
        checkpoint=out/'frozen_checkpoints'/f'{run.name}.npz';checkpoint.parent.mkdir(exist_ok=True)
        for attempt in range(10):
            try:
                checkpoint.write_bytes((run/'best.npz').read_bytes());m=LeafHashForest.load(checkpoint);break
            except (ValueError,EOFError,OSError):
                if attempt==9:raise
                time.sleep(.2)
        try:
            m.validate_hash_encoding(args.hash_encoding)
        except ValueError as exc:
            raise ValueError(f'{run.name}: {exc}') from exc
        calibration = validation_threshold(m, args.association_rule, args.matching_backend,
                                           hash_encoding=args.hash_encoding)
        folder = out/run.name;folder.mkdir()
        write(folder/'validation_threshold.json', calibration)
        specs[run.name]=dict(run_dir=str(run),checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),round=m.metadata['completed_metric_rounds'],threshold=calibration['threshold'],threshold_origin=calibration['threshold_origin'],association_rule=args.association_rule,hash_encoding=args.hash_encoding)
    if not specs:raise ValueError('No best.npz models under run-root')
    write(out/'frozen_test_plan.json',dict(models=specs,selection='Current validation-best, frozen before testing',no_test_recalibration=True))
    measured=[];results={};cached={};names_digest=None;palette=['#111111','#e68613','#37934b','#8f50ad','#1677bd']
    for i,(name,spec) in enumerate(specs.items()):
        m=LeafHashForest.load(spec['checkpoint']);meta=m.metadata;splits,groups=read_splits(meta['split_dir']);names=select_names(splits['test'],args.limit,2026)
        assert not set(names)&(set(meta['train_names'])|set(meta['val_names']))
        assert not set(groups['test'])&(set(groups['train'])|set(groups['val']))
        digest=hashlib.sha256('\n'.join(names).encode()).hexdigest()
        if names_digest is None:names_digest=digest
        assert names_digest==digest
        before=time.perf_counter();key=json.dumps(meta['preprocessing'],sort_keys=True)
        if key not in cached:cached[key]=load_features(meta,names,args.feature_cache_dir)
        x,y=cached[key];preparation=time.perf_counter()-before
        before = time.perf_counter()
        a = m.encode(x, 'inflow', hash_encoding=args.hash_encoding)
        b = m.encode(y, 'outflow', hash_encoding=args.hash_encoding)
        encoding = time.perf_counter() - before
        before=time.perf_counter()
        payload = count_codes(a, b, args.association_rule, args.matching_backend)
        positive,negative=payload['positive'],payload['negative'];rankings=payload['rankings'];timing=payload['timing']
        matching=time.perf_counter()-before;n=len(names)
        stats = histogram_metrics(positive, negative, args.association_rule,
                                  spec['threshold'], meta['validation']['target_fpr'])
        r=dict(name=name,checkpoint=spec['checkpoint'],checkpoint_sha256=spec['checkpoint_sha256'],round=spec['round'],threshold_origin=spec['threshold_origin'],hash_encoding=args.hash_encoding,hash_bits=a.n_bits,code_bytes_per_flow=a.shape[1]*a.itemsize,raw_input_features=x.shape[1],test_names_sha256=digest,matching_backend=args.matching_backend,matching_timing=timing,preparation_seconds=preparation,encoding_seconds=encoding,matching_seconds=matching,**stats,**rankings)
        folder=out/name;write(folder/'eval_test.json',r)
        np.savez_compressed(folder/'score_counts.npz',positive=positive,negative=negative,pairs=np.array(n),checkpoint_sha256=np.array(spec['checkpoint_sha256']),test_names_sha256=np.array(digest),association_rule=np.array(args.association_rule))
        c=make_curve(positive,negative,r,name,palette[i%len(palette)])
        np.savetxt(folder/'thresholds.csv',np.column_stack([c['thresholds'],c['recall'],c['fpr'],c['precision'],c['tp'],c['fp']]),delimiter=',',header='threshold,tpr,fpr,precision,tp,fp',comments='')
        measured.append(dict(counts=str(folder/'score_counts.npz'),result=str(folder/'eval_test.json'),label=f"{name} / {args.association_rule} (r{r['round']})",color=palette[i%len(palette)],linestyle='-'));results[name]=r
        if args.association_rule=='distance' and args.limit==0:
            previous=Path(spec['run_dir'])/f"test_best_round{spec['round']:03d}"/name
            if (previous/'eval_test.json').exists():
                original=json.loads((previous/'eval_test.json').read_text())
                if original['checkpoint_sha256']==spec['checkpoint_sha256'] and original['test_names_sha256']==digest:
                    measured.append(dict(counts=str(previous/'score_counts.npz'),result=str(previous/'eval_test.json'),label=f"{name} / top2margin (r{r['round']})",color=palette[i%len(palette)],linestyle='--'))
        print(name,r['round'],r['tpr'],r['precision'],flush=True)
    references=None
    if args.limit==0:
        comparisons=load_comparisons()
        for entry in comparisons['measured']:
            if (ROOT/entry['counts']).exists() and (ROOT/entry['result']).exists():measured.append(entry)
        references=comparisons['reference_methods']
    manifest=dict(pairs=n,test_names_sha256=names_digest,measured=measured,reference_methods=references,title=f'opt匹配规则对比：{args.association_rule}' if not args.limit else 'opt流程检查：测试子集')
    write(out/'comparison_manifest.json',manifest);curves=render_comparison(out/'comparison_manifest.json')
    write(out/'comparison.json',dict(results=results))
    lines=['# opt当前验证最佳模型测试','', f'本轮采用 `{args.hash_encoding}` 和 `{args.association_rule}`。模型和阈值在测试前冻结；改变规则时仅用验证集重新标定阈值，不按测试结果选模或调阈值。','', '| 模型 | 轮次 | TPR | FPR | Precision | Recall@1 |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for c in curves:
        r=c['reference'];lines.append(f"| {c['label']} | {r.get('round',r.get('best_round','—'))} | {r['tpr']:.3%} | {r['fpr']:.6%} | {r['precision']:.3%} | {r['tie_adjusted_recall_at_1']:.3%} |")
    lines+=['','![ROC](roc_test_comparison.png)','','![PR](pr_test_comparison.png)','', '† 方法为已有截图估读，不是同协议实测，仅作参考。全部原始计数、阈值表、冻结模型和来源记录均在本目录。']
    (out/'RESULTS.md').write_text('\n'.join(lines));print('Report:',out/'RESULTS.md')
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
