"""Correct the geometric face fit using the real face tracker.

The page's face tracker was run on pictures of this scan's own skin surface, rendered at four known
head angles. work/meas.json holds what the tracker reported, work/expect.json what was rendered.
The difference is a small fixed turn and shift, solved here and applied in step4_export.py.
The shift along the viewing direction cannot be seen in a flat picture, so it is solved per view
and discarded.
"""
import json, numpy as np
from scipy.spatial.transform import Rotation as Rot
meas=json.load(open('work/meas.json')); exp=json.load(open('work/expect.json'))
names=list(exp); rows=[]; rhs=[]; Ks=[]
for i,k in enumerate(names):
    m=meas[k]; e=exp[k]; Rm=np.array(m['R']); Re=np.array(e['R']); sm,se=m['s'],e['s']; tm=np.array(m['t']); te=np.array(e['t'])
    tK=Rm.T@(te-tm)/sm; d=Rm.T@np.array([0,0,1.0]); Ks.append((se/sm,Rm.T@Re))
    for r in range(3):
        row=np.zeros(3+len(names)); row[r]=1; row[3+i]=d[r]; rows.append(row); rhs.append(tK[r])
sol=np.linalg.lstsq(np.array(rows),np.array(rhs),rcond=None)[0]
sK=float(np.exp(np.mean([np.log(a[0]) for a in Ks]))); RK=Rot.from_matrix(np.array([a[1] for a in Ks])).mean().as_matrix()
np.savez('work/calib.npz',s=sK,R=RK,t=sol[:3])
print('shift mm',sol[:3].round(2),'scale',round(sK,4),'turn deg',np.rad2deg(Rot.from_matrix(RK).as_rotvec()).round(2))
