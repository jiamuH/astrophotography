"""Dark-subtract, align and combine the J0341+1720 light frames (each 2x2 RGGB cell becomes one RGB pixel)."""
import warnings; warnings.filterwarnings('ignore')
import glob, numpy as np
from concurrent.futures import ProcessPoolExecutor
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import affine_transform, maximum_filter, median_filter, gaussian_filter, zoom
from xisf_reader import read_xisf
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..'))   # the astrophotography folder, for the pipeline package
from pipeline.core import centroid
B='/Volumes/Jiamu12/asiair_data/'
DARK=B+'Calibration_data/Dark/masterdark_300s_dec10_24.xisf'
FILES=sorted(glob.glob(B+'Dec_12_2026/Autorun/Light/J0341p1720/Light*.fit'))
def load(f):
    d=fits.getdata(f).astype('f4')-read_xisf(DARK)[0][0]*65535
    return np.stack([d[0::2,0::2],(d[0::2,1::2]+d[1::2,0::2])/2,d[1::2,1::2]])
def background(im,n=64):
    H,W=im.shape; h,w=H//n,W//n; m=np.median(im[:h*n,:w*n].reshape(h,n,w,n).transpose(0,2,1,3).reshape(h,w,-1),2)
    m=median_filter(m,5,mode='nearest'); yy,xx=np.mgrid[0:H,0:W]
    from scipy.ndimage import map_coordinates
    return map_coordinates(m,[(yy-(n-1)/2)/n,(xx-(n-1)/2)/n],order=1,mode='nearest').astype('f4')
def detect(im,n=600):
    g=gaussian_filter(im,1); H,W=im.shape; pk=(g==maximum_filter(g,25))&(g>300)&(g<12000)
    y,x=np.where(pk); k=(x>60)&(x<W-60)&(y>60)&(y<H-60); x,y=x[k],y[k]; o=np.argsort(-g[y,x])[:n]
    return np.array([centroid(im,a,b) for a,b in zip(x[o],y[o])])
def half(w,x,y,inv=False):       # binned pixel <-> sky
    if inv: a,b=w.all_world2pix(x,y,0); return (a-.5)/2,(b-.5)/2
    return w.all_pix2world(2*x+.5,2*y+.5,0)
def job(a):
    f,ref,flux0,sky=a; c=load(f); bg=np.stack([background(q) for q in c]); c-=bg; L=c.mean(0); w=WCS(fits.getheader(f))
    x,y=half(w,*sky,inv=True); H,W=L.shape; ok=(x>8)&(x<W-8)&(y>8)&(y<H-8)
    m=np.full((len(x),3),np.nan)
    for i in np.where(ok)[0]:
        t=centroid(L,x[i],y[i]); m[i]=centroid(L,t[0],t[1]) if np.hypot(t[0]-x[i],t[1]-y[i])<3 else np.nan
    k=np.isfinite(m[:,0]); A=np.column_stack([ref[:,0],ref[:,1],np.ones(len(ref))])
    for _ in range(6):
        sx=np.linalg.lstsq(A[k],m[k,0],rcond=None)[0]; sy=np.linalg.lstsq(A[k],m[k,1],rcond=None)[0]
        r=np.hypot(A@sx-m[:,0],A@sy-m[:,1]); k=np.isfinite(r)&(r<max(.15,3*np.nanmedian(r[k])))
    scale=np.median(flux0[k]/m[k,2]); M=[[sy[1],sy[0]],[sx[1],sx[0]]]
    out=np.stack([affine_transform(q,M,offset=[sy[2],sx[2]],order=3,cval=np.nan,output='f4') for q in c])*scale
    s=1.4826*np.median(abs(L-np.median(L)))*scale
    return out,scale,s,k.sum(),np.median(r[k]),np.median(bg,axis=(1,2))
if __name__=='__main__':
    c=load(FILES[0]); c-=np.stack([background(q) for q in c]); st=detect(c.mean(0)); w0=WCS(fits.getheader(FILES[0])); sky=half(w0,st[:,0],st[:,1])
    with ProcessPoolExecutor(5) as ex: R=list(ex.map(job,[(f,st[:,:2],st[:,2],sky) for f in FILES]))
    for i,r in enumerate(R): print('frame %2d  flux scale %.3f  noise %.1f ADU  %d stars  alignment residual %.3f px  sky R,G,B %s'%(i+1,r[1],r[2],r[3],r[4],np.round(r[5])))
    cube=np.stack([r[0] for r in R]); wt=np.array([1/r[2]**2 for r in R]); out=np.empty(cube.shape[1:],'f4'); n=len(R)
    for j in range(0,cube.shape[2],100):
        q=cube[:,:,j:j+100]; med=np.nanmedian(q,0); s=np.array([r[2] for r in R])[:,None,None,None]*1.8
        g=np.isfinite(q)&(abs(q-med)<4*np.sqrt(s**2+(.15*med)**2)); W=wt[:,None,None,None]*g
        out[:,j:j+100]=np.where(g.any(0),(np.where(g,q,0)*W).sum(0)/np.maximum(W.sum(0),1e-12),0)
    h=w0.celestial.to_header(relax=True) if False else fits.getheader(FILES[0])
    h2=fits.Header({'EXPTIME':300.*n,'NCOMBINE':n}); h2['COMMENT']='2x2 superpixel RGB, dark subtracted, background subtracted, aligned to frame 1'
    fits.writeto('stack/J0341p1720_stack_70min.fits',out,h2,overwrite=True)
    fits.writeto('stack/J0341p1720_frame1_aligned.fits',R[0][0],overwrite=True)
    cut=[int(v) for v in half(w0,55.46321304,17.34716435,inv=True)]; print('quasar binned pixel',cut)
    np.save('stack/aligned_cutouts.npy',cube[:,:,cut[1]-300:cut[1]+300,cut[0]-300:cut[0]+300]); np.save('stack/weights.npy',wt); np.save('stack/cutout_origin.npy',np.array([cut[0]-300,cut[1]-300]))
