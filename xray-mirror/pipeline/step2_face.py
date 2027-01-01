import numpy as np
from scipy.spatial import cKDTree
from common import *
z=np.load('work/ct_stage1b.npz'); skin_v=z['skin_v'].astype(np.float64); skin_f=z['skin_f']
sn=vnormals(skin_v,skin_f)
OBJ='data/mediapipe/canonical_face_model.obj'
C=np.array([[float(x) for x in l.split()[1:4]] for l in open(OBJ) if l.startswith('v ')])*10.0   # mm
def umeyama(A,B,w=None,scale=True):
    w=np.ones(len(A)) if w is None else w; w=w/w.sum()
    ma=(A*w[:,None]).sum(0); mb=(B*w[:,None]).sum(0); A0=A-ma; B0=B-mb
    H=(A0*w[:,None]).T@B0; U,S,Vt=np.linalg.svd(H); d=np.sign(np.linalg.det(Vt.T@U.T)); Dm=np.diag([1,1,d])
    R=Vt.T@Dm@U.T; s=(S*np.diag(Dm)).sum()/((A0**2).sum(1)*w).sum() if scale else 1.0
    return s,R,mb-s*R@ma
# outward-facing front surface only
front=skin_v[:,1]>np.percentile(skin_v[:,1],35)
P=skin_v[front]; tree=cKDTree(P)
xmid=np.median(skin_v[:,0])
cand=np.where(np.abs(P[:,0]-xmid)<20)[0]; nose=P[cand[np.argmax(P[cand,1])]]; print('nose tip CT',nose,'xmid',xmid)
# reference face axes (x to the subject's left, y up, z forward) expressed in scan axes (right, anterior, superior)
R0=np.column_stack([[-1,0,0],[0,0,1],[0,1,0]]); assert np.allclose(R0@[0,0,1],[0,1,0]) and np.allclose(R0@[0,1,0],[0,0,1]) and np.linalg.det(R0)>0
def rotx(a):
    c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
best=None
for pitch in np.deg2rad(np.arange(-40,41,8)):
    for s0 in (0.9,1.0,1.1,1.2):
        R=rotx(pitch)@R0; s=s0; t=nose-s*R@C[1]
        for it in range(60):
            Q=s*(C@R.T)+t; dist,idx=tree.query(Q)
            thr=np.percentile(dist,85); m=dist<=thr
            s,R,t=umeyama(C[m],P[idx[m]])
        Q=s*(C@R.T)+t; dist,idx=tree.query(Q); score=np.sort(dist)[:int(len(dist)*0.85)].mean()
        if best is None or score<best[0]: best=(score,s,R,t,pitch,s0)
score,s,R,t,pitch,s0=best
print('best score mm',score,'scale',s,'init pitch',np.rad2deg(pitch),s0); print(R); print(t)
Q=s*(C@R.T)+t
np.savez('work/face_fit.npz',s=s,R=R,t=t,C=C)
c=skin_v.mean(0)
key=[1,10,152,33,263,168,234,454,61,291]
ex=[(Q,(0,1,0)),(Q[key],(1,0,0))]
save([splat(skin_v,sn,VIEW_FRONT,center=c,size=460,scale=1.8,extra=ex),splat(skin_v,sn,VIEW_SIDE,center=c,size=460,scale=1.8,extra=ex)],'chk_face.png')
