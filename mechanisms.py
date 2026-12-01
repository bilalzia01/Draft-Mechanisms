"""Batched PAVA, checked against scipy.optimize.isotonic_regression."""
import numpy as np
import ctypes
from pathlib import Path

_LIBPATH=Path(__file__).resolve().parent/'build/pava_batch.so'
_NATIVE=None
if _LIBPATH.exists():
    _NATIVE=ctypes.CDLL(str(_LIBPATH)).mmu_batch
    _ARRAY=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    _NATIVE.argtypes=[_ARRAY,_ARRAY,ctypes.c_double,ctypes.c_size_t,ctypes.c_size_t,_ARRAY]
    _NATIVE.restype=ctypes.c_int

def tie_values(sorted_records,values):
    w=np.asarray(sorted_records);v=np.asarray(values,float);batch,n=w.shape
    change=np.diff(w,axis=1)!=0
    start=np.maximum.accumulate(np.c_[np.zeros(batch,int),np.where(change,np.arange(1,n),0)],axis=1)
    end=np.minimum.accumulate(np.c_[np.where(change,np.arange(1,n),n),np.full(batch,n)][:,::-1],axis=1)[:,::-1]
    cum=np.r_[0,np.cumsum(v)]
    return (cum[end]-cum[start])/(end-start)

def mmu_sorted(sorted_records,values,kappa):
    w=np.asarray(sorted_records);v=np.asarray(values,float);batch,n=w.shape
    if np.any(np.diff(w,axis=1)<0) or len(v)!=n or np.any(np.diff(v)>0) or kappa<0:
        raise ValueError('Ordered records, decreasing values and nonnegative kappa required')
    if _NATIVE is not None:
        w=np.ascontiguousarray(w,dtype=np.float64);v=np.ascontiguousarray(v)
        out=np.empty(w.shape,dtype=np.float64)
        if _NATIVE(w,v,kappa,batch,n,out):raise MemoryError('PAVA workspace')
        return out
    base=kappa*w;raw=base+v
    sums=np.zeros((batch,n));counts=np.zeros((batch,n),np.int16)
    top=np.full(batch,-1);rows=np.arange(batch)
    for column in range(n):
        top+=1;sums[rows,top]=raw[:,column];counts[rows,top]=1
        while True:
            active=rows[top>0]
            if not len(active):break
            t=top[active]
            merge=(sums[active,t-1]*counts[active,t]>sums[active,t]*counts[active,t-1])
            active=active[merge]
            if not len(active):break
            t=top[active]
            sums[active,t-1]+=sums[active,t];counts[active,t-1]+=counts[active,t]
            top[active]-=1
    valid=np.arange(n)[None,:]<=top[:,None]
    counts=np.where(valid,counts,0)
    ends=np.cumsum(counts,axis=1);block=np.zeros(batch,int);z=np.empty((batch,n))
    for column in range(n):
        block+=(ends[rows,block]<=column)
        z[:,column]=sums[rows,block]/counts[rows,block]
    return z-base
