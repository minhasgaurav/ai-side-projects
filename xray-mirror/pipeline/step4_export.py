import numpy as np, scipy.ndimage as ndi, gzip, json, struct, time, os
from skimage import measure
import fast_simplification as fs, trimesh
from common import *
OUT='assets_raw'; os.makedirs(OUT,exist_ok=True)
VOX=float(os.environ.get('VOX','1.6'))
z=np.load('work/ct_stage1b.npz'); ff=np.load('work/face_fit.npz'); bf=np.load('work/brain_fit.npz')
s,R,t,C=float(ff['s']),ff['R'],ff['t'],ff['C']; A=bf['A']
ct,ca=load_nii('CT_Philips'); mni,ma=load_nii('mni152'); cav=np.load('work/cavity.npy'); body=z['body']
cal=np.load('work/calib.npz'); sK,RK,tK=float(cal['s']),cal['R'],cal['t']
# geometric fit (ICP) first, then the correction measured with the real face tracker on this head
to_can=lambda p: sK*((((p-t)@R)/s)@RK.T)+tK
from_can=lambda c: s*((((c-tK)@RK)/sK)@R.T)+t
def clean(v,f,minfaces):
    m=trimesh.Trimesh(v,f,process=False); parts=m.split(only_watertight=False)
    parts=[p for p in parts if len(p.faces)>=minfaces]; m=trimesh.util.concatenate(parts); return np.asarray(m.vertices),np.asarray(m.faces)
def decim(v,f,target):
    v2,f2=fs.simplify(v.astype(np.float32),f.astype(np.int32),target_count=target,agg=5); return v2,f2
def morton(q):
    def part(x):
        x=x.astype(np.uint64)&0x3ff; x=(x|(x<<16))&0x30000ff; x=(x|(x<<8))&0x300f00f; x=(x|(x<<4))&0x30c30c3; x=(x|(x<<2))&0x9249249; return x
    return part(q[:,0])|(part(q[:,1])<<1)|(part(q[:,2])<<2)
def zz(a): a=((a.astype(np.int64)+32768)%65536)-32768; return ((a<<1)^(a>>63)).astype(np.uint32)   # wrap into 16 bits, then zigzag
def write_mesh(name,v,f):
    lo=v.min(0); hi=v.max(0); q=np.round((v-lo)/(hi-lo)*65535).astype(np.int64)
    assert len(v)<65536, len(v)
    # order triangles along a space-filling curve, then number vertices by first use
    cen=q[f].mean(1); order=np.argsort(morton((cen/64).astype(np.int64))); f=f[order]
    flat=f.reshape(-1); _,first=np.unique(flat,return_index=True); vorder=flat[np.sort(first)]
    remap=np.empty(len(v),np.int64); remap[vorder]=np.arange(len(vorder)); q=q[vorder]; f=remap[f]
    # rotate each triangle so its smallest index comes first (keeps winding)
    k=np.argmin(f,1); f=np.stack([f[np.arange(len(f)),k],f[np.arange(len(f)),(k+1)%3],f[np.arange(len(f)),(k+2)%3]],1)
    dq=np.diff(q,axis=0,prepend=np.zeros((1,3),np.int64))
    d0=np.diff(f[:,0],prepend=0); d1=f[:,1]-f[:,0]; d2=f[:,2]-f[:,0]
    pos=zz(dq).astype('<u2')            # deltas wrap inside 16 bits
    idx=np.stack([zz(d0),d1.astype(np.uint32),d2.astype(np.uint32)],1).astype('<u2')
    with open(f'{OUT}/{name}.bin','wb') as fh:
        fh.write(struct.pack('<II',len(v),len(f)))
        fh.write(np.ascontiguousarray(pos.T).tobytes()); fh.write(np.ascontiguousarray(idx.T).tobytes())
    # verify by decoding
    raw=open(f'{OUT}/{name}.bin','rb').read(); nv,nf=struct.unpack('<II',raw[:8])
    P=np.frombuffer(raw,'<u2',nv*3,8).reshape(3,nv).T.astype(np.int64); P=(P>>1)^-(P&1); Q=np.cumsum(P,0)&0xFFFF
    I=np.frombuffer(raw,'<u2',nf*3,8+nv*6).reshape(3,nf).T.astype(np.int64); i0=np.cumsum((I[:,0]>>1)^-(I[:,0]&1))&0xFFFF; F=np.stack([i0,i0+I[:,1],i0+I[:,2]],1)
    assert (Q==q).all() and (F==f).all(), 'decode mismatch'
    sz=len(raw); gz=len(gzip.compress(raw,6))
    print(name,'verts',len(v),'faces',len(f),'bytes',sz,'gz',gz)
    return {'lo':[round(float(x),3) for x in lo],'hi':[round(float(x),3) for x in hi],'nv':int(len(v)),'nf':int(len(f))}
meta={}
# ---- skull
bv=to_can(z['bone_v'].astype(np.float64)); bfc=z['bone_f']
keep=bv[:,1]>-165; idx=np.full(len(bv),-1); idx[keep]=np.arange(keep.sum()); fm=keep[bfc].all(1); bv=bv[keep]; bfc=idx[bfc[fm]]
bv,bfc=clean(bv,bfc,300)
bv,bfc=decim(bv,bfc,int(os.environ.get('SKULL_F','110000')))
meta['skull']=write_mesh('skull',bv,bfc)
# ---- brain surface from atlas T1
ts=ndi.gaussian_filter(mni,0.8)
v,f,_,_=measure.marching_cubes(ts,float(os.environ.get('BRAIN_LVL','22'))); f=f[:,::-1]
vw=(np.c_[v,np.ones(len(v))]@ma.T)[:,:3]; vc=(np.c_[vw,np.ones(len(vw))]@A.T)[:,:3]; brv=to_can(vc)
if np.linalg.det(ma[:3,:3])*np.linalg.det(A[:3,:3])<0: f=f[:,::-1]
brv,f=clean(brv,f,2000)
brv,brf=decim(brv,f,int(os.environ.get('BRAIN_F','90000')))
meta['brain']=write_mesh('brain',brv,brf)
# ---- anonymous matte: heavily smoothed head shape (no identifiable facial detail)
sm=ndi.gaussian_filter(body.astype(np.float32),6.0)
v,f,_,_=measure.marching_cubes(sm[::2,::2,::2],0.5); f=f[:,::-1]; v=v*2
mv=to_can((np.c_[v,np.ones(len(v))]@ca.T)[:,:3])
keep=mv[:,1]>-138; idx=np.full(len(mv),-1); idx[keep]=np.arange(keep.sum()); fm=keep[f].all(1); mv=mv[keep]; f=idx[f[fm]]
mv,mf=decim(mv,f,9000)
meta['matte']=write_mesh('matte',mv,mf)
# ---- fused scan volume on a canonical grid
sk=to_can(z['skin_v'].astype(np.float64))
lo=np.array([np.floor(sk[:,0].min())-2, -138.0, np.floor(sk[:,2].min())-2]); hi=np.array([np.ceil(sk[:,0].max())+2, np.ceil(sk[:,1].max())+3, np.ceil(sk[:,2].max())+2])
dims=np.ceil((hi-lo)/VOX).astype(int); hi=lo+dims*VOX
gx,gy,gz_=[lo[i]+(np.arange(dims[i])+0.5)*VOX for i in range(3)]
G=np.stack(np.meshgrid(gx,gy,gz_,indexing='ij'),-1).reshape(-1,3)
W=from_can(G); ci=(np.c_[W,np.ones(len(W))]@np.linalg.inv(ca).T)[:,:3]
hu=ndi.map_coordinates(ct,ci.T,order=1,mode='constant',cval=-1024)
inb=ndi.map_coordinates(ndi.gaussian_filter(body.astype(np.float32),1.0),ci.T,order=1,mode='constant',cval=0)
cv=ndi.map_coordinates(ndi.gaussian_filter(cav.astype(np.float32),1.2),ci.T,order=1,mode='constant',cval=0)
mi=(np.c_[(np.c_[W,np.ones(len(W))]@np.linalg.inv(A).T)[:,:3],np.ones(len(W))]@np.linalg.inv(ma).T)[:,:3]
t1=ndi.map_coordinates(mni,mi.T,order=1,mode='constant',cval=0)
# intensity design (0..255): air 0, soft tissue ~55-80, brain 70-200 by T1, bone 215-255
soft=np.clip((hu+150)/250,0,1)*70+np.clip((hu-20)/60,0,1)*12
bone=np.clip((hu-180)/500,0,1)
brainI=np.clip(t1/88.0,0,1); brainI=40+brainI**0.9*165
val=soft*(1-bone)+(215+40*np.clip((hu-400)/900,0,1))*bone
wbr=np.clip(cv*1.4,0,1)*np.clip(t1/6.0,0,1)*(1-bone)
csf=np.clip(cv*1.4,0,1)*(1-np.clip(t1/6.0,0,1))*(1-bone)
val=val*(1-wbr-csf)+brainI*wbr+22*csf
val=val*np.clip(inb*2,0,1)
vol=np.clip(val,0,255).astype(np.uint8).reshape(dims)          # index [x,y,z]
volT=np.ascontiguousarray(vol.transpose(2,1,0))               # z,y,x order so x is fastest (WebGL 3D texture layout)
open(f'{OUT}/volume.bin','wb').write(volT.tobytes())
print('volume dims',dims,'bytes',volT.size,'gz',len(gzip.compress(volT.tobytes(),6)))
meta['volume']={'lo':[float(x) for x in lo],'hi':[float(x) for x in hi],'dims':[int(x) for x in dims],'vox':VOX}
# ---- landmarks + procrustes weights
import re
txt=open('data/mediapipe/geometry_pipeline_metadata_landmarks.pbtxt').read()
w=[(int(a),float(b)) for a,b in re.findall(r'procrustes_landmark_basis \{ landmark_id: (\d+) weight: ([0-9.e-]+) \}',txt)]
meta['basis']=[{'i':i,'w':round(wt,6),'p':[round(float(x),3) for x in C[i]]} for i,wt in w]
meta['canon']=[[round(float(x),2) for x in p] for p in C]
meta['head']={'top':round(float(sk[:,1].max()),1),'chin':round(float(C[152][1]),1)}
json.dump(meta,open(f'{OUT}/meta.json','w'),separators=(',',':'))
print('meta bytes',os.path.getsize(f'{OUT}/meta.json'), 'basis',len(w), 'head',meta['head'], 'vol lo/hi',lo,hi)
# ---- checks
from PIL import Image
CF=np.array([[1,0,0],[0,1,0],[0,0,1]],float); CS=np.array([[0,0,-1],[0,1,0],[1,0,0]],float)
c=np.array([0,-10,-40.0])
save([splat(bv,vnormals(bv,bfc),CF,center=c,size=420,scale=1.5),splat(bv,vnormals(bv,bfc),CS,center=c,size=420,scale=1.5),
      splat(brv,vnormals(brv,brf),CF,center=c,size=420,scale=1.5),splat(brv,vnormals(brv,brf),CS,center=c,size=420,scale=1.5)],'chk_export.png')
save([splat(mv,vnormals(mv,mf),CF,center=c,size=420,scale=1.5,extra=[(C,(0,1,0))]),splat(mv,vnormals(mv,mf),CS,center=c,size=420,scale=1.5,extra=[(C,(0,1,0))])],'chk_matte.png')
# volume slices: axial (const y), sagittal (const x), coronal (const z)
def rs(a): return np.kron(a,np.ones((2,2),np.uint8))
ax=vol[:,int((40-lo[1])/VOX),:].T[::-1]; sa=vol[int((0-lo[0])/VOX),:,:][::-1]; co=vol[:,:,int((-70-lo[2])/VOX)].T[::-1]
H=max(a.shape[0] for a in (ax,sa,co)); pad=lambda a: np.pad(a,((0,H-a.shape[0]),(0,0)))
Image.fromarray(rs(np.hstack([pad(ax),pad(sa),pad(co)]))).save('chk_volume.png')
