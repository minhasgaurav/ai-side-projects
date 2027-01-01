import numpy as np, scipy.ndimage as ndi, time
from scipy.optimize import minimize
from common import *
t0=time.time()
ct,ca=load_nii('CT_Philips'); mni,ma=load_nii('mni152')
# --- intracranial cavity in CT
soft=(ct>-5)&(ct<90)
er=ndi.binary_erosion(soft,iterations=6)
lab,n=ndi.label(er); sizes=ndi.sum(er,lab,range(1,n+1)); 
order=np.argsort(sizes)[::-1][:5]
for i in order:
    com=ndi.center_of_mass(lab==(i+1)); print('comp',i+1,'vox',int(sizes[i]),'com(world)',(np.array([*com,1])@ca.T)[:3].round(1))
# choose biggest whose centroid z is high
best=None
for i in order:
    com=(np.array([*ndi.center_of_mass(lab==(i+1)),1])@ca.T)[:3]
    if sizes[i]>200000 and (best is None or com[2]>best[1][2]): best=(i+1,com)
cav=lab==best[0]
cav=ndi.binary_dilation(cav,iterations=7)&soft
cav=ndi.binary_fill_holes(cav)
vol_cc=cav.sum()*np.prod(np.abs(np.diag(ca)[:3]))/1000; print('cavity cc',vol_cc)
np.save('work/cavity.npy',cav)
brain=mni>8
print('mni brain cc',brain.sum()*abs(np.linalg.det(ma[:3,:3]))/1000)
# --- registration on coarse grids: sample MNI mask at CT-cavity grid points
step=4
gi=np.stack(np.meshgrid(np.arange(0,ct.shape[0],step),np.arange(0,ct.shape[1],step),np.arange(0,ct.shape[2],step),indexing='ij'),-1).reshape(-1,3)
gw=(np.c_[gi,np.ones(len(gi))]@ca.T)[:,:3]
cavg=cav[gi[:,0],gi[:,1],gi[:,2]].astype(np.float32)
bs=ndi.gaussian_filter(brain.astype(np.float32),2.0); mai=np.linalg.inv(ma)
ccen=gw[cavg>0].mean(0)
bi=np.argwhere(brain); bw=(np.c_[bi,np.ones(len(bi))]@ma.T)[:,:3]; bcen=bw.mean(0)
print('centroids ct',ccen,'mni',bcen)
def rot(rx,ry,rz):
    cx,sx,cy,sy,cz,sz=np.cos(rx),np.sin(rx),np.cos(ry),np.sin(ry),np.cos(rz),np.sin(rz)
    Rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]]);Ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]]);Rz=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    return Rz@Ry@Rx
def A_of(p):
    R=rot(*p[0:3]); S=np.diag(p[6:9]); M=R@S
    A=np.eye(4); A[:3,:3]=M; A[:3,3]=ccen+p[3:6]-M@bcen   # ct_world = M (mni_world - bcen) + ccen + t
    return A
def cost(p):
    A=A_of(p); Ai=np.linalg.inv(A)
    mw=(np.c_[gw,np.ones(len(gw))]@Ai.T)[:,:3]; mv=(np.c_[mw,np.ones(len(mw))]@mai.T)[:,:3]
    b=ndi.map_coordinates(bs,mv.T,order=1,mode='constant')
    inter=(b*cavg).sum(); return 1-2*inter/(b.sum()+cavg.sum()+1e-6)
best=None
for pitch in np.deg2rad([-30,-20,-10,0,10]):
    p0=np.array([pitch,0,0,0,0,0,1,1,1],float)
    r=minimize(cost,p0,method='Powell',options={'xtol':1e-3,'ftol':1e-4,'maxiter':4000})
    print('pitch',np.rad2deg(pitch),'-> dice',1-r.fun, np.round(r.x,3))
    if best is None or r.fun<best.fun: best=r
p=best.x; A=A_of(p); print('final dice',1-best.fun,'params',np.round(p,4))
np.savez('work/brain_fit.npz',A=A,p=p)
# check image: CT sagittal + coronal mid-slices with transformed brain outline
Ai=np.linalg.inv(A)
def overlay(axis,idx):
    shp=list(ct.shape); 
    if axis==0: ii=np.stack(np.meshgrid([idx],np.arange(shp[1]),np.arange(shp[2]),indexing='ij'),-1).reshape(-1,3); shape2=(shp[1],shp[2])
    else: ii=np.stack(np.meshgrid(np.arange(shp[0]),[idx],np.arange(shp[2]),indexing='ij'),-1).reshape(-1,3); shape2=(shp[0],shp[2])
    w=(np.c_[ii,np.ones(len(ii))]@ca.T)[:,:3]; mv=(np.c_[(np.c_[w,np.ones(len(w))]@Ai.T)[:,:3],np.ones(len(w))]@mai.T)[:,:3]
    t1=ndi.map_coordinates(mni,mv.T,order=1).reshape(shape2)
    c=np.clip((ct[ii[:,0],ii[:,1],ii[:,2]].reshape(shape2)+200)/1800,0,1)
    rgb=np.stack([c,c,c],-1); m=t1>8; rgb[m]=np.stack([t1[m]/91*0.2+c[m]*0.3, t1[m]/91, t1[m]/91*0.6],-1)
    return (np.clip(rgb,0,1).transpose(1,0,2)[::-1]*255).astype(np.uint8)
from PIL import Image
xi=int(round((np.linalg.inv(ca)@[ccen[0],0,0,1])[0])); yi=int(round((np.linalg.inv(ca)@[0,ccen[1],0,1])[1]))
a=overlay(0,xi); b=overlay(1,yi)
H=max(a.shape[0],b.shape[0]); pad=lambda im: np.pad(im,((0,H-im.shape[0]),(0,0),(0,0)))
Image.fromarray(np.hstack([pad(a),pad(b)])).resize((int((a.shape[1]+b.shape[1])*1.6),int(H*1.6))).save('chk_brainfit.png')
print('time',time.time()-t0)
