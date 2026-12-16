"""Image functions shared by every stack: XISF reading, debayering, star detection and centroids, alignment, hot pixels, smooth sky.
Moved unchanged from quasar_photo/xisf_reader.py, quasar_photo/stack_frames.py, neptune_stack/stack_neptune.py, ngc1360/stack_ngc1360.py
and ngc1999/stack_ngc1999.py; those files now import them from here."""
import re,struct,numpy as np
from scipy.ndimage import affine_transform,convolve,gaussian_filter,maximum_filter,median_filter
KC=np.array([[1,2,1],[2,4,2],[1,2,1]],'f4')/4; KG=np.array([[0,1,0],[1,4,1],[0,1,0]],'f4')/4
def read_xisf(path, header_only=False):
    """Minimal reader for uncompressed monolithic PixInsight XISF images."""
    with open(path,'rb') as f:
        assert f.read(8)==b'XISF0100'; n=struct.unpack('<I',f.read(4))[0]; f.read(4); h=f.read(n).decode('utf8','replace').rstrip('\0')
        tag=re.search(r'<Image [^>]*>',h).group(0); at=dict(re.findall(r'(\w+)="([^"]*)"',tag))
        if header_only: return h,at
        assert 'compression' not in at, at
        _,off,size=at['location'].split(':'); f.seek(int(off)); b=f.read(int(size))
    W,H,C=map(int,at['geometry'].split(':')); dt={'Float32':'<f4','UInt16':'<u2','Float64':'<f8'}[at['sampleFormat']]
    return np.frombuffer(b,dt).reshape(C,H,W),at
def debayer(d):
    """RGGB mosaic -> red, green, blue planes at full resolution (bilinear)."""
    o=np.zeros((3,)+d.shape,'f4'); o[0,0::2,0::2]=d[0::2,0::2]; o[1,0::2,1::2]=d[0::2,1::2]; o[1,1::2,0::2]=d[1::2,0::2]; o[2,1::2,1::2]=d[1::2,1::2]
    return np.stack([convolve(o[0],KC),convolve(o[1],KG),convolve(o[2],KC)])
def centroid(im,x,y,h=3):
    i,j=int(round(y)),int(round(x)); c=im[i-h:i+h+1,j-h:j+h+1].clip(0); Y,X=np.mgrid[i-h:i+h+1,j-h:j+h+1]
    return (c*X).sum()/c.sum(),(c*Y).sum()/c.sum(),c.sum()
def detect(L,n=250):
    """The n brightest stars (x, y, flux) of a sky-subtracted plane."""
    g=gaussian_filter(L,1.5); s=1.4826*np.median(abs(g)); H,W=L.shape
    y,x=np.where((g==maximum_filter(g,41))&(g>12*s)); k=(x>80)&(x<W-80)&(y>80)&(y<H-80); x,y=x[k],y[k]; o=np.argsort(-g[y,x])[:n]
    return np.array([centroid(L,*centroid(L,a,b,5)[:2],5) for a,b in zip(x[o],y[o])])
def align(c,ref,s):
    """Map the planes c onto the reference star list ref (affine), given the frame's stars s. Returns aligned planes, transform, matched stars, residual [px], flux scale."""
    d=(s[:,None,:2]-ref[None,:,:2]).reshape(-1,2); R=400; d=d[(abs(d)<R).all(1)]; h,a,b=np.histogram2d(d[:,0],d[:,1],bins=200,range=[[-R,R]]*2)
    j=np.unravel_index(h.argmax(),h.shape); t=np.array([a[j[0]]+2,b[j[1]]+2]); D=np.hypot(*(s[:,None,:2]-ref[None,:,:2]-t).transpose(2,0,1)); m=D.argmin(0); near=D.min(0)<8; k=near
    A=np.column_stack([ref[:,:2],np.ones(len(ref))]); T=s[m,:2]
    for _ in range(8): p=np.linalg.lstsq(A[k],T[k],rcond=None)[0]; r=np.hypot(*(A@p-T).T); k=near&(r<max(.3,3*np.median(r[k])))
    for _ in range(3):   # match again using the fitted rotation, so stars near the edges are included
        D=np.hypot(*(s[:,None,:2]-(A@p)[None]).transpose(2,0,1)); m=D.argmin(0); near=D.min(0)<3; T=s[m,:2]; k=near
        for _ in range(5): p=np.linalg.lstsq(A[k],T[k],rcond=None)[0]; r=np.hypot(*(A@p-T).T); k=near&(r<max(.3,3*np.median(r[k])))
    fl=float(np.median(ref[k,2]/s[m][k,2])); M=[[p[1,1],p[0,1]],[p[1,0],p[0,0]]]
    return np.stack([affine_transform(q,M,offset=[p[2,1],p[2,0]],order=3,cval=np.nan,output='f4')*fl for q in c]),p,k.sum(),float(np.median(r[k])),fl
def hot_pixels(dark):
    """Hot (and cold) pixels of a master dark in counts: far from the median of their row neighbours."""
    hot=dark-median_filter(dark,(1,5)); s=1.4826*np.median(abs(hot)); return abs(hot)>max(15*s,60)
def normalise_flat(f):
    """Each of the four Bayer colour pixels divided by its median."""
    for i in (0,1):
        for j in (0,1): f[i::2,j::2]/=np.median(f[i::2,j::2])
    return f
def blocks(d,n=48):
    h,w=d.shape[0]//n,d.shape[1]//n; return np.nanmedian(d[:h*n,:w*n].reshape(h,n,w,n).transpose(0,2,1,3).reshape(h,w,-1)[:,:,::11],2)
def smooth(v,shape,n=48,deg=2):
    """Second-degree polynomial through block values, outliers rejected, evaluated at full resolution."""
    H,W=shape; y,x=np.mgrid[:v.shape[0],:v.shape[1]]; X,Y=((x*n+n/2)/W*2-1).ravel(),((y*n+n/2)/H*2-1).ravel(); P=[(i,j) for i in range(deg+1) for j in range(deg+1-i)]
    A=np.stack([X**i*Y**j for i,j in P],-1); z=v.ravel(); k=np.isfinite(z)
    for _ in range(8): c=np.linalg.lstsq(A[k],z[k],rcond=None)[0]; r=z-A@c; s=1.4826*np.nanmedian(abs(r[k])); k=np.isfinite(z)&(abs(r)<3*s+1e-6)
    gx=np.arange(W)/W*2-1; gy=np.arange(H)/H*2-1; return sum((q*np.outer(gy**j,gx**i)).astype('f4') for q,(i,j) in zip(c,P))
