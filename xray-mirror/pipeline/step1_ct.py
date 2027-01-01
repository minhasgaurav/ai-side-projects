import numpy as np, scipy.ndimage as ndi, time
from skimage import measure
from common import *
t=time.time()
d,aff=load_nii('CT_Philips'); print(d.shape, aff)
sp=np.abs(np.diag(aff)[:3]); print('spacing',sp)
# --- skin
body=d>-350
lab,n=ndi.label(body); sizes=ndi.sum(body,lab,range(1,n+1)); body=lab==(1+np.argmax(sizes))
body=ndi.binary_fill_holes(body)
# fill holes slice-wise too (airways open to outside stay open; fine)
body=ndi.binary_opening(body,iterations=2)
lab,n=ndi.label(body); sizes=ndi.sum(body,lab,range(1,n+1)); body=lab==(1+np.argmax(sizes))
sm=ndi.gaussian_filter(body.astype(np.float32),1.2)
v,f,_,_=measure.marching_cubes(sm,0.5)
skin_v=(np.c_[v,np.ones(len(v))]@aff.T)[:,:3]; skin_f=f
print('skin',skin_v.shape,skin_f.shape, skin_v.min(0), skin_v.max(0))
# --- bone
bs=ndi.gaussian_filter(d,0.6)
bone=bs>260
lab,n=ndi.label(bone); sizes=ndi.sum(bone,lab,range(1,n+1)); keep=np.zeros(n+1,bool); keep[1:]=sizes>400; bone=keep[lab]
print('bone comps kept',keep.sum(), 'of',n)
bfield=np.where(bone,bs,np.minimum(bs,200))
v,f,_,_=measure.marching_cubes(bfield,260)
bone_v=(np.c_[v,np.ones(len(v))]@aff.T)[:,:3]; bone_f=f
print('bone',bone_v.shape,bone_f.shape)
np.savez_compressed('work/ct_stage1.npz',skin_v=skin_v.astype(np.float32),skin_f=skin_f.astype(np.int32),bone_v=bone_v.astype(np.float32),bone_f=bone_f.astype(np.int32),body=body,aff=aff)
sn=vnormals(skin_v,skin_f); bn=vnormals(bone_v,bone_f); c=skin_v.mean(0)
save([splat(skin_v,sn,VIEW_FRONT,center=c),splat(skin_v,sn,VIEW_SIDE,center=c)],'chk_skin.png')
save([splat(bone_v,bn,VIEW_FRONT,center=c),splat(bone_v,bn,VIEW_SIDE,center=c)],'chk_bone.png')
print('time',time.time()-t)
