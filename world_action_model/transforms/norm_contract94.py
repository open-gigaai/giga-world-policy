"""Named fields and physical values in the canonical 94-dimensional layout."""
import numpy as np

DIM = 94
LAYOUT = {'left_joint': [0,7], 'left_xyz': [7,10], 'left_rot6d': [10,16],
          'left_gripper': [16,17], 'left_hand': [17,41], 'right_joint': [41,48],
          'right_xyz': [48,51], 'right_rot6d': [51,57], 'right_gripper': [57,58],
          'right_hand': [58,82], 'base_velocity': [82,85], 'torso': [85,86], 'reserved': [86,94]}
ROTATION = [slot for side in ('left', 'right') for slot in range(*LAYOUT[f'{side}_rot6d'])]

def quat_to_rot6d(q):
    q=np.asarray(q,dtype=np.float64)
    norms=np.linalg.norm(q,axis=-1)
    good=np.isfinite(q).all(-1)&np.isfinite(norms)&(norms>1e-8)
    q=q/np.where(good,norms,1)[...,None]
    x,y,z,w=np.moveaxis(q,-1,0)
    out=np.stack([1-2*(y*y+z*z),2*(x*y+z*w),2*(x*z-y*w),
                  2*(x*y-z*w),1-2*(x*x+z*z),2*(y*z+x*w)],axis=-1)
    return out.astype(np.float32),good

def convert(matrices,mapping,kind):
    n=len(next(iter(matrices.values())))
    out=np.zeros((n,DIM),np.float32);mask=np.zeros(DIM,bool);valid=np.ones(n,bool)
    for op in mapping['fields'][kind]:
        v=matrices[op['key']][:,op['src']]
        valid &= np.isfinite(v).all(1)
        if op['mode']=='quat_xyzw':v,good=quat_to_rot6d(v);valid &= good
        elif op['mode']=='rot6d':
            a,b=v[:,:3],v[:,3:]
            valid &= (np.abs(np.linalg.norm(a,axis=1)-1)<0.02)&(np.abs(np.linalg.norm(b,axis=1)-1)<0.02)&(np.abs((a*b).sum(1))<0.02)
        out[:,op['dst']]=v;mask[op['dst']]=True
    valid &= np.isfinite(out).all(1)
    return out,mask,valid

def valid_runs(valid, horizon):
    """[start, count] of eligible starts; each t..t+horizon must be valid."""
    v=np.asarray(valid,bool)
    if horizon<1:raise ValueError('positive horizon required')
    edges=np.diff(np.r_[False,v,False].astype(np.int8))
    starts=np.flatnonzero(edges==1);lengths=np.flatnonzero(edges==-1)-starts-horizon
    return np.stack([starts[lengths>0],lengths[lengths>0]],axis=1).astype(np.int64)

def normalize(values, mask, stats):
    values=np.asarray(values,np.float32);mask=np.asarray(mask,bool)
    if not np.isfinite(values).all():raise ValueError('non-finite input: never nan_to_num')
    lo=np.asarray(stats['q01'],np.float32);hi=np.asarray(stats['q99'],np.float32)
    if lo.shape!=(DIM,) or hi.shape!=(DIM,) or not np.isfinite([lo,hi]).all() or np.any(hi<lo):raise ValueError('invalid norm')
    span=hi-lo;nonconstant=span>1e-6
    y=np.clip(2*(values-lo)/np.where(nonconstant,span,1)-1,-1,1)
    y[...,~nonconstant]=0
    y[...,~mask]=0
    if not np.isfinite(y).all():raise ValueError('non-finite normalized output')
    return y.astype(np.float32)
