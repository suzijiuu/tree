"""Train-only regularized canonical features for paired flow forests."""
from __future__ import annotations
import numpy as np
from sklearn.utils.extmath import randomized_svd


def fit_paired_projection(x,y,dimensions=32,pca_dimensions=128,ridge=.1,clip=20.,seed=2031):
    """Fit separate standardized PCA/CCA maps, using aligned TRAIN pairs only.

    Original inputs are retained by the caller. Validation never enters means,
    scales, PCA, cross-covariance, or component selection.
    """
    x,y=np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    if x.shape!=y.shape or x.ndim!=2 or len(x)<3 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Expected finite aligned training features')
    if dimensions<1 or pca_dimensions<dimensions or not np.isfinite(ridge) or ridge<=0 or not np.isfinite(clip) or clip<=0:
        raise ValueError('Invalid canonical projection settings')
    state={'clip':np.array(clip),'raw_dim':np.array(x.shape[1])}
    latent=[]
    for side,values in [('inflow',x),('outflow',y)]:
        logged=np.sign(values)*np.log1p(np.abs(values))
        mean=logged.mean(axis=0);scale=logged.std(axis=0)
        scale=np.where(scale>np.finfo(float).eps,scale,1.)
        normalized=np.clip((logged-mean)/scale,-clip,clip)
        # Clipping can shift the mean; center again before covariance fitting.
        center=normalized.mean(axis=0)
        centered=normalized-center
        rank=min(pca_dimensions,len(values)-1,values.shape[1])
        _,_,vt=randomized_svd(centered,n_components=rank,random_state=seed,flip_sign=True)
        basis=vt.T
        z=centered@basis
        state[side+'_mean']=mean;state[side+'_scale']=scale
        state[side+'_center']=center;state[side+'_basis']=basis
        latent.append(z)
    a,b=latent;n=len(a)-1
    def inverse_root(cov):
        eigenvalues,vectors=np.linalg.eigh(cov+ridge*np.eye(len(cov)))
        return (vectors/np.sqrt(eigenvalues))@vectors.T
    wa,wb=inverse_root(a.T@a/n),inverse_root(b.T@b/n)
    u,correlations,vt=np.linalg.svd(wa@(a.T@b/n)@wb,full_matrices=False)
    k=min(dimensions,u.shape[1])
    for side,z,w,rotation in [('inflow',a,wa,u[:,:k]),('outflow',b,wb,vt.T[:,:k])]:
        transform=w@rotation
        # Common per-component scale retains paired alignment in tree thresholds.
        state[side+'_map']=state[side+'_basis']@transform
        del state[side+'_basis']
    state['correlations']=correlations[:k]
    return state


def project_paired_features(x,side,state):
    if side not in ('inflow','outflow'):
        raise ValueError('Unknown projection side')
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=int(state['raw_dim']) or not np.isfinite(x).all():
        raise ValueError('Expected finite original input features')
    logged=np.sign(x)*np.log1p(np.abs(x))
    z=np.clip((logged-state[side+'_mean'])/state[side+'_scale'],-float(state['clip']),float(state['clip']))
    canonical=(z-state[side+'_center'])@state[side+'_map']
    return np.asarray(canonical,dtype=np.float32)


def validate_projection(state):
    required={'clip','raw_dim','correlations'}|{side+'_'+key for side in ('inflow','outflow') for key in ('mean','scale','center','map')}
    if set(state) != required or any(not np.isfinite(v).all() for v in state.values()):
        raise ValueError('Invalid paired projection state')
    if state['raw_dim'].ndim!=0 or state['clip'].ndim!=0 or state['correlations'].ndim!=1:
        raise ValueError('Invalid projection scalar/component shapes')
    raw=int(state['raw_dim']);k=len(state['correlations'])
    if raw<1 or raw!=float(state['raw_dim']) or k<1 or float(state['clip'])<=0:
        raise ValueError('Invalid projection layout')
    for side in ('inflow','outflow'):
        if state[side+'_map'].shape!=(raw,k) or any(state[side+'_'+key].shape!=(raw,) for key in ('mean','scale','center')) or np.any(state[side+'_scale']<=0):
            raise ValueError('Invalid projection arrays')


def projection_width(state):
    return len(state['correlations'])
