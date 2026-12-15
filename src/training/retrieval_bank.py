"""Per-anchor hard/random candidate banks with exact sparse Hamming updates."""
from __future__ import annotations
import numpy as np
from training.leaf_metric import LeafRetrievalObjective
from common.metric_forest import hamming_matrix


class LeafRetrievalBankObjective(LeafRetrievalObjective):
    """Mine each anchor against its entire pool, freeze edges during proposals.

    Mining uses bounded anchor blocks; cached loss evaluations use O(N*K)
    distances, where K is hard + random negatives plus the true match once.
    Inflow/outflow rows remain aligned; reverse retrieval has its own bank.
    """
    def __init__(self,inflow,outflow,batch_size,rng,bank_hard_negatives=32,
                 bank_random_negatives=32,bank_block_rows=64,**kwargs):
        if bank_hard_negatives<1 or bank_random_negatives<0 or bank_block_rows<1:
            raise ValueError('Invalid per-anchor bank budget')
        if kwargs.get('retrieval_weight',0.)<=0:
            raise ValueError('Per-anchor banks require positive retrieval_weight')
        kwargs['_defer_batches']=True
        super().__init__(inflow,outflow,batch_size,rng,**kwargs)
        self.batches,self.candidate_ids,self.directions,self.distances=[],[],[],[]
        n=len(self.inflow)
        hard=min(bank_hard_negatives,n-1)
        random=min(bank_random_negatives,n-1-hard)
        for direction in range(2 if self.symmetric_loss else 1):
            source,target=(self.outflow,self.inflow) if direction else (self.inflow,self.outflow)
            for start in range(0,n,bank_block_rows):
                ids=np.arange(start,min(n,start+bank_block_rows),dtype=np.int64)
                # Full-pool mining is transient and blocked. No N-by-N cache.
                distance=self._distance_matrix(source[ids],target)
                positive=distance[np.arange(len(ids)),ids].copy()
                distance[np.arange(len(ids)),ids]=distance.max()+1
                tie_order=rng.permutation(n)
                nearest=tie_order[np.argsort(distance[:,tie_order],axis=1,kind='stable')[:,:hard]]
                candidates=np.empty((len(ids),1+hard+random),dtype=np.int64)
                candidates[:,0]=ids
                candidates[:,1:1+hard]=nearest
                for row,anchor in enumerate(ids):
                    allowed=np.ones(n,dtype=bool)
                    allowed[anchor]=False;allowed[nearest[row]]=False
                    candidates[row,1+hard:]=rng.choice(np.flatnonzero(allowed),random,replace=False)
                selected=distance[np.arange(len(ids))[:,None],candidates].copy()
                # Restore true-pair distances overwritten for negative mining.
                selected[:,0]=positive
                self.batches.append(ids);self.candidate_ids.append(candidates)
                self.directions.append(direction);self.distances.append(self.distance_scale*selected)

    def _replacement_distances(self,bit,inflow,outflow):
        for ids,candidates,direction,distance in zip(self.batches,self.candidate_ids,self.directions,self.distances):
            source,target=(self.outflow,self.inflow) if direction else (self.inflow,self.outflow)
            new_source,new_target=(outflow,inflow) if direction else (inflow,outflow)
            old=source[ids,bit,None]!=target[candidates,bit]
            new=new_source[ids,None]!=new_target[candidates]
            yield distance+self.distance_scale*(new.astype(np.int32)-old.astype(np.int32))

    def gradient_matrix(self):
        """d(total objective)/d(cross-side distance), for WORK proposals only.

        Aggregate duplicate edges across the two retrieval directions. The
        caller uses this dense working-pool matrix for candidate screening;
        guard acceptance still evaluates the exact sparse objective.
        """
        gradient=np.zeros((len(self.inflow),len(self.outflow)),dtype=float)
        count=sum(len(ids) for ids in self.batches)
        for ids,candidates,direction,distance in zip(self.batches,self.candidate_ids,self.directions,self.distances):
            logits=-distance/self.retrieval_temperature
            logits-=logits.max(axis=1)[:,None]
            probability=np.exp(logits);probability/=probability.sum(axis=1)[:,None]
            values=-self.retrieval_weight*probability/self.retrieval_temperature
            values[:,0]+=self.retrieval_weight/self.retrieval_temperature+2*self.positive_weight*distance[:,0]
            anchors=np.broadcast_to(ids[:,None],candidates.shape)
            rows,cols=(candidates,anchors) if direction else (anchors,candidates)
            np.add.at(gradient,(rows.ravel(),cols.ravel()),values.ravel()/count)
        return gradient

    def _statistics(self,distances):
        count=pos_sum=neg_sum=pos_squared=ce_sum=probability=tie_recall=0.
        for distance in distances:
            positive=distance[:,0].astype(float)
            negative=distance[:,1:].min(axis=1)
            logits=(positive[:,None]-distance)/self.retrieval_temperature
            maximum=logits.max(axis=1)
            ce=maximum+np.log(np.exp(logits-maximum[:,None]).sum(axis=1))
            closest=distance.min(axis=1)
            count+=len(distance);pos_sum+=positive.sum();neg_sum+=negative.sum()
            pos_squared+=np.square(positive).sum();ce_sum+=ce.sum()
            probability+=np.exp(-ce).sum()
            tie_recall+=np.sum((positive==closest)/np.sum(distance==closest[:,None],axis=1))
        positive_loss,retrieval_loss=pos_squared/count,ce_sum/count
        return {'loss':float(self.positive_weight*positive_loss+self.retrieval_weight*retrieval_loss),
                'candidate_count_per_anchor':int(self.candidate_ids[0].shape[1]),
                'retrieval_loss':float(retrieval_loss),'weighted_retrieval_loss':float(self.retrieval_weight*retrieval_loss),
                'positive_loss':float(positive_loss),'weighted_positive_loss':float(self.positive_weight*positive_loss),
                'positive_match_probability_mean':float(probability/count),
                'batch_tie_adjusted_recall_at_1':float(tie_recall/count),
                'positive_distance_mean':float(pos_sum/count),'hard_negative_distance_mean':float(neg_sum/count),
                'hard_negative_minus_positive_mean':float((neg_sum-pos_sum)/count)}


def retrieval_pool_probe(inflow,outflow,ids,temperature,symmetric,block_rows,candidate_bank=None):
    """Read-only retrieval diagnostic against the entire current TRAINING pool."""
    count=positive_sum=negative_sum=ties=strict=ce_sum=0.
    scale=float(getattr(candidate_bank,'distance_scale',2.))
    bank_nearest=None;coverage=bank_negative_sum=0.
    if candidate_bank is not None and hasattr(candidate_bank,'candidate_ids'):
        bank_nearest=np.empty((2 if symmetric else 1,len(inflow)))
        for anchors,direction,distance in zip(candidate_bank.batches,candidate_bank.directions,candidate_bank.distances):
            bank_nearest[direction,anchors]=distance[:,1:].min(axis=1)
    for direction in range(2 if symmetric else 1):
        source,target=(outflow,inflow) if direction else (inflow,outflow)
        for start in range(0,len(ids),block_rows):
            selected=ids[start:start+block_rows]
            distance=scale*hamming_matrix(source[selected],target)
            positive=distance[np.arange(len(selected)),selected].copy()
            logits=(positive[:,None]-distance)/temperature
            maximum=logits.max(axis=1)
            ce_sum+=np.sum(maximum+np.log(np.exp(logits-maximum[:,None]).sum(axis=1)))
            closest=distance.min(axis=1)
            ties+=np.sum((positive==closest)/np.sum(distance==closest[:,None],axis=1))
            distance[np.arange(len(selected)),selected]=np.inf
            negative=distance.min(axis=1)
            if bank_nearest is not None:
                cached=bank_nearest[direction,selected]
                coverage+=np.sum(cached==negative);bank_negative_sum+=cached.sum()
            strict+=np.sum(positive<negative)
            count+=len(selected);positive_sum+=positive.sum();negative_sum+=negative.sum()
    result = {'probe_pairs':len(ids),'candidate_pairs':len(inflow),'retrieval_loss':float(ce_sum/count),
            'tie_adjusted_recall_at_1':float(ties/count),'strict_recall_at_1':float(strict/count),
            'positive_distance_mean':float(positive_sum/count),'nearest_negative_mean':float(negative_sum/count)}
    if bank_nearest is not None:
        result.update(bank_nearest_coverage=float(coverage/count),bank_nearest_negative_mean=float(bank_negative_sum/count))
    return result
