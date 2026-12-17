"""Wrapper for the whole-task bootstrap kernel."""
import ctypes
import os
import numpy as np
from numpy.ctypeslib import ndpointer

def cluster(y, score, pid, weights):
    y=np.ascontiguousarray(y,dtype=np.float64)
    score=np.ascontiguousarray(score,dtype=np.float64)
    pid=np.ascontiguousarray(pid,dtype=np.int32)
    weights=np.ascontiguousarray(weights,dtype=np.int32)
    n=weights.shape[1]
    if not (len(y)==len(score)==len(pid)) or pid.min()!=0 or pid.max()!=n-1:
        raise ValueError('Candidate/task arrays do not align with bootstrap clusters')
    lib=ctypes.CDLL(os.environ['CLUSTER_LIB'])
    f=lib.draws
    f.argtypes=[ctypes.c_int]*3+[ndpointer(t,flags='C_CONTIGUOUS') for t in [np.int32,np.float64,np.int32,np.float64]]
    f.restype=None
    pos=np.bincount(pid,weights=y); count=np.bincount(pid)
    order=np.lexsort((score,pid)); a=pid[order]; v=score[order]; z=y[order]
    starts=np.flatnonzero(np.r_[True,(a[1:]!=a[:-1])|(v[1:]!=v[:-1])])
    plus=np.add.reduceat(z,starts); minus=np.diff(np.r_[starts,len(z)])-plus
    g=a[starts]; offset=np.cumsum(count-pos)-(count-pos)
    wins=np.bincount(g,weights=plus*(np.cumsum(minus)-offset[g]-.5*minus))
    pairs=pos*(count-pos); end=np.r_[g[1:]!=g[:-1],True]
    top=plus[end]/(plus+minus)[end]
    credit=np.ascontiguousarray(np.column_stack((wins/np.maximum(1,pairs),pairs>0,top)),dtype=np.float64)
    j=score.argsort()
    rows=np.ascontiguousarray(np.column_stack((pid[j],y[j],np.r_[np.diff(score[j])!=0,True])).astype(np.int32))
    out=np.empty((len(weights),3),dtype=np.float64)
    f(len(score),n,len(weights),rows,credit,weights,out)
    return out,top,count,pos
