"""Source-aware, bounded review of exact training-guard losses."""
from training.leaf_metric import retrieval_improves


def review_node_trials(trials, fitted_keys, cfg, before_guard, evaluate, diagnostics):
    """Review work-ranked candidates; callback only evaluates the fixed train guard.

    With a fitted quota, ordinary/08 candidates retain their original budget.
    Without it, preserve the legacy mixed shortlist for controlled ablations.
    No new random sampling or validation data are involved.
    """
    ranked=sorted(enumerate(trials),key=lambda item:item[1][0])
    def source(trial):
        return 'fitted' if (trial[1],trial[3],trial[4],trial[5],trial[6]) in fitted_keys else 'base'
    if cfg.node_guard_fitted_candidates:
        base=[item for item in ranked if source(item[1])=='base'][:cfg.node_guard_candidates]
        fitted=[item for item in ranked if source(item[1])=='fitted'][:cfg.node_guard_fitted_candidates]
        shortlist=sorted(base+fitted,key=lambda item:item[1][0])
    else:
        shortlist=ranked[:cfg.node_guard_candidates]
    audit={'guard_candidates_checked':0,'guard_feasible_candidates':0,
           'guard_selected_work_rank':None,'guard_gain_over_first':0.}
    selected=None
    first_loss=None
    selected_key=None
    rank_by_id={i:rank+1 for rank,(i,_) in enumerate(ranked)}
    for index,trial in shortlist:
        bucket=source(trial)
        diagnostics['guard_review_'+bucket]+=1
        audit['guard_candidates_checked']+=1
        evaluated=evaluate(trial)
        if evaluated is None:
            continue
        ga,gb,stats=evaluated
        if not retrieval_improves(before_guard,stats,cfg.min_gain):
            diagnostics['guard_loss_reject']+=1
            continue
        diagnostics['guard_pass_'+bucket]+=1
        audit['guard_feasible_candidates']+=1
        if first_loss is None:
            first_loss=stats['loss']
        # Work loss breaks equal guard loss ties; stable rank resolves exact ties.
        key=(stats['loss'],trial[0],rank_by_id[index])
        if selected is None or key<selected_key:
            selected=(trial,ga,gb,stats)
            selected_key=key
            audit['guard_selected_work_rank']=rank_by_id[index]
        if cfg.node_guard_selection=='first_improving':
            break
    if selected is not None:
        diagnostics['guard_choice_'+source(selected[0])]+=1
        audit['guard_gain_over_first']=float(first_loss-selected[3]['loss'])
        if audit['guard_gain_over_first']>0:
            diagnostics['guard_better_than_first']+=1
            diagnostics['guard_gain_over_first_total']+=audit['guard_gain_over_first']
    return selected,audit
