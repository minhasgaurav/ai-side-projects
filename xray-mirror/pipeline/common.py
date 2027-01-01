import numpy as np, nibabel as nib
from PIL import Image
D='data/niivue-demo-images/'
def load_nii(name):
    im=nib.load(D+name+'.nii.gz'); d=np.asarray(im.dataobj).astype(np.float32)
    return d, im.affine.astype(np.float64)
def vnormals(v,f):
    n=np.zeros_like(v); a=v[f[:,0]]; b=v[f[:,1]]; c=v[f[:,2]]; fn=np.cross(b-a,c-a)
    for i in range(3): np.add.at(n,f[:,i],fn)
    return n/(np.linalg.norm(n,axis=1,keepdims=True)+1e-12)
def splat(v,n,R,size=520,scale=2.0,center=None,extra=None,col=None):
    """orthographic point render. R rows = (right, up, toward viewer) in world coords."""
    c=v.mean(0) if center is None else center
    p=(v-c)@R.T; nn=n@R.T
    img=np.zeros((size,size,3),np.float32); zb=np.full((size,size),-1e9,np.float32)
    x=(p[:,0]*scale+size/2).astype(int); y=(size/2-p[:,1]*scale).astype(int)
    ok=(x>=0)&(x<size)&(y>=0)&(y<size)&(nn[:,2]>-0.2)
    sh=np.clip(nn[:,2],0,1)*0.85+0.15
    order=np.argsort(p[ok,2]); xi=x[ok][order]; yi=y[ok][order]; s=sh[ok][order]
    base=np.ones(3) if col is None else np.array(col)
    for dx in (0,1):
        for dy in (0,1):
            xx=np.clip(xi+dx,0,size-1); yy=np.clip(yi+dy,0,size-1)
            img[yy,xx]=s[:,None]*base
    if extra is not None:
        for pts,color in extra:
            q=(pts-c)@R.T; xq=(q[:,0]*scale+size/2).astype(int); yq=(size/2-q[:,1]*scale).astype(int)
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    xx=np.clip(xq+dx,0,size-1); yy=np.clip(yq+dy,0,size-1); img[yy,xx]=color
    return (np.clip(img,0,1)*255).astype(np.uint8)
# view matrices in RAS world: rows right, up, toward-viewer
VIEW_FRONT=np.array([[-1,0,0],[0,0,1],[0,1,0]],float)   # viewer in front (anterior), subject's left on image right -> right = -x(R)?? viewer sees subject's right on image left: image right = subject left = -R = -x
VIEW_SIDE=np.array([[0,1,0],[0,0,1],[1,0,0]],float)     # viewer at subject's right side, looking toward -x... image right = anterior
VIEW_TOP=np.array([[-1,0,0],[0,1,0],[0,0,1]],float)
def save(arrs,path):
    Image.fromarray(np.hstack(arrs)).save(path)
