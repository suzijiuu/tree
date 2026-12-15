"""Exact batch retrieval-softmax objective and sparse one-hot leaf updates."""
from __future__ import annotations
import copy
import numpy as np
from common.metric_forest import hamming_matrix, make_batches


class LeafRetrievalObjective:
    def __init__(self, inflow, outflow, batch_size, rng, distance_scale=2.,
                 positive_weight=.0003, retrieval_weight=1., retrieval_temperature=4.,
                 symmetric_loss=True, _defer_batches=False):
        self.inflow=np.asarray(inflow,dtype=np.int32).copy()
        self.outflow=np.asarray(outflow,dtype=np.int32).copy()
        if self.inflow.ndim!=2 or self.inflow.shape!=self.outflow.shape:
            raise ValueError('Expected aligned two-dimensional leaf codes')
        if not np.isfinite(distance_scale) or distance_scale<=0 or not np.isfinite(retrieval_temperature) or retrieval_temperature<=0:
            raise ValueError('Distance scale and retrieval temperature must be positive')
        if not np.isfinite(positive_weight) or positive_weight<0 or not np.isfinite(retrieval_weight) or retrieval_weight<=0:
            raise ValueError('Invalid retrieval weights')
        self.distance_scale=distance_scale;self.positive_weight=positive_weight
        self.retrieval_weight=retrieval_weight;self.retrieval_temperature=retrieval_temperature
        self.symmetric_loss=symmetric_loss
        self.batches=[] if _defer_batches else make_batches(len(inflow),batch_size,rng)
        self.distances=[distance_scale*self._distance_matrix(self.inflow[ids],self.outflow[ids]) for ids in self.batches]

    def _distance_matrix(self,a,b):return hamming_matrix(a,b)

    def _replacement_distances(self,bit,inflow,outflow):
        for ids,distance in zip(self.batches,self.distances):
            old=self.inflow[ids,bit,None]!=self.outflow[None,ids,bit]
            new=inflow[ids,None]!=outflow[None,ids]
            yield distance+self.distance_scale*(new.astype(np.int32)-old.astype(np.int32))

    def _statistics(self,distances):
        positive_sum=negative_sum=positive_squared=retrieval_sum=probability=tie_recall=0.
        count=0
        for original in distances:
            for distance in ([original,original.T] if self.symmetric_loss else [original]):
                positive=distance.diagonal().astype(np.float64)
                logits=(positive[:,None]-distance)/self.retrieval_temperature
                maximum=logits.max(axis=1)
                ce=maximum+np.log(np.exp(logits-maximum[:,None]).sum(axis=1))
                retrieval_sum+=ce.sum();probability+=np.exp(-ce).sum()
                nearest=distance.min(axis=1)
                tie_recall+=np.sum((positive==nearest)/np.sum(distance==nearest[:,None],axis=1))
                masked=distance.copy();np.fill_diagonal(masked,np.max(distance)+1)
                negative=masked.min(axis=1).astype(np.float64)
                positive_sum+=positive.sum();negative_sum+=negative.sum()
                positive_squared+=np.square(positive).sum();count+=len(distance)
        positive_loss=positive_squared/count;retrieval_loss=retrieval_sum/count
        return dict(loss=float(self.positive_weight*positive_loss+self.retrieval_weight*retrieval_loss),
                    positive_loss=float(positive_loss),weighted_positive_loss=float(self.positive_weight*positive_loss),
                    retrieval_loss=float(retrieval_loss),weighted_retrieval_loss=float(self.retrieval_weight*retrieval_loss),
                    positive_match_probability_mean=float(probability/count),batch_tie_adjusted_recall_at_1=float(tie_recall/count),
                    positive_distance_mean=float(positive_sum/count),hard_negative_distance_mean=float(negative_sum/count),
                    hard_negative_minus_positive_mean=float((negative_sum-positive_sum)/count))

    def statistics(self):return self._statistics(self.distances)
    def evaluate(self,bit,inflow,outflow):return self._statistics(self._replacement_distances(bit,inflow,outflow))
    def fork(self,bit,inflow,outflow):
        result=copy.copy(self);result.inflow=self.inflow.copy();result.outflow=self.outflow.copy()
        result.commit(bit,inflow,outflow);return result
    def commit(self,bit,inflow,outflow):
        self.distances=list(self._replacement_distances(bit,inflow,outflow))
        self.inflow[:,bit]=inflow;self.outflow[:,bit]=outflow


def retrieval_improves(before,after,min_gain):return before['loss']-after['loss']>min_gain
