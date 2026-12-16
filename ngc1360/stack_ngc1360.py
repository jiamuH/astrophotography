"""Calibrate (dark, flat), align and combine the NGC 1360 frames at full resolution -> ngc1360_stack.fits (R,G,B planes, linear).
Options: --test (4 frames, writes ngc1360_stack_test.fits), --flat FILE (another master flat, XISF), --workers N"""
import warnings; warnings.filterwarnings('ignore')
import sys,glob,time,argparse,numpy as np; sys.path[:0]=['../quasar_photo','../neptune_stack']
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits; from scipy.ndimage import affine_transform,median_filter
from xisf_reader import read_xisf; from stack_neptune import debayer,detect
import os as _os,sys as _sys; _sys.path.insert(0,_os.path.join(_os.path.dirname(_os.path.abspath(__file__)),'..'))   # the astrophotography folder, for the pipeline package
from pipeline.core import align,hot_pixels,normalise_flat
B='/Volumes/Jiamu12/asiair_data/'; F=sorted(glob.glob(B+'Dec_12_2026/Plan/Light/NGC 1360/Light*.fit'))
def master(flat):
    R=lambda p:read_xisf(p)[0][0]*65535
    dark=R(B+'Calibration_data/Dark/masterdark_120s_nov28_25.xisf').astype('f4'); f=fits.getdata(flat).astype('f4') if flat.endswith('.fits') else (R(flat)-R(B+'Calibration_data/Bias/Masterbias_gain100.xisf')).astype('f4')   # .fits = made by calibration/make_flat.py, bias already subtracted
    return dark,normalise_flat(f),hot_pixels(dark)
def plane(d,n=32,deg=2):
    """Smooth sky (second-degree polynomial) fitted to block medians with stars and nebula rejected."""
    H,W=d.shape; h,w=H//n,W//n; v=np.median(d[:h*n,:w*n].reshape(h,n,w,n).transpose(0,2,1,3).reshape(h*w,-1)[:,::7],1)
    y,x=np.mgrid[:h,:w]; u=lambda a,N:(a*n+n/2)/N*2-1; T=lambda x,y:np.stack([x**i*y**j for i in range(deg+1) for j in range(deg+1-i)],-1)
    A=T(u(x,W).ravel(),u(y,H).ravel()); k=np.ones(v.size,bool)
    for _ in range(10): c=np.linalg.lstsq(A[k],v[k],rcond=None)[0]; r=v-A@c; s=1.4826*np.median(abs(r[k])); k=(r<2*s)&(r>-3*s)
    X=np.arange(W)/W*2-1; Y=np.arange(H)/H*2-1; o=np.zeros((H,W),'f4'); m=0
    for i in range(deg+1):
        for j in range(deg+1-i): o+=(c[m]*np.outer(Y**j,X**i)).astype('f4'); m+=1
    return o
def calibrate(f,M):
    dark,flat,bad=M; d=(fits.getdata(f).astype('f4')-dark)/flat
    y,x=np.where(bad); k=(x>1)&(x<d.shape[1]-2)&(y>1)&(y<d.shape[0]-2); y,x=y[k],x[k]   # hot pixels: median of same-colour neighbours
    d[y,x]=np.median([d[y-2,x],d[y+2,x],d[y,x-2],d[y,x+2]],0)
    c=debayer(d); sky=[plane(q) for q in c]; return np.stack([q-b for q,b in zip(c,sky)]),[float(b.mean()) for b in sky]
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--test',action='store_true'); ap.add_argument('--flat',default=B+'Calibration_data/Flat/masterflat_rgb_dec17_25.xisf'); ap.add_argument('--workers',type=int,default=8); o=ap.parse_args()
    t0=time.time(); files=F[::12] if o.test else F; M=master(o.flat); print('hot pixels repaired per frame: %d'%M[2].sum(),flush=True)
    mid=files[len(files)//2]; ref=detect(calibrate(mid,M)[0][1],400); cube=np.empty((len(files),3)+M[0].shape,'f4'); noise=np.empty(len(files))
    def job(i):
        c,sky=calibrate(files[i],M); s=detect(c[1],400); a,p,n,r,fl=align(c,ref,s); cube[i]=a; noise[i]=1.4826*np.nanmedian(abs(a[1]-np.nanmedian(a[1])))
        return '%s  sky %s  shift %6.1f %6.1f px  %3d stars  alignment residual %.2f px  flux scale %.3f  noise %.1f'%(files[i][-28:-9],np.round(sky),*(p.T@[3124,2088,1]-[3124,2088]),n,r,fl,noise[i])
    with ThreadPoolExecutor(o.workers) as ex:
        for i,l in enumerate(ex.map(job,range(len(files)))): print('%2d/%d %s  [%.0f s]'%(i+1,len(files),l,time.time()-t0),flush=True)
    wt=(1/noise**2)[:,None,None,None].astype('f4'); out=np.zeros(cube.shape[1:],'f4'); tot=np.zeros(len(range(0,out.shape[1],100)))
    def comb(y):
        q=cube[:,:,y:y+100]; md=np.nanmedian(q,0); s=noise[:,None,None,None].astype('f4')*1.5
        g=abs(q-md)<4*np.sqrt(s**2+(.12*md)**2+.3*abs(md)); out[:,y:y+100]=(np.where(g,q,0)*wt).sum(0)/np.maximum((g*wt).sum(0),1e-9); tot[y//100]=1-g.mean()
    with ThreadPoolExecutor(o.workers) as ex: list(ex.map(comb,range(0,out.shape[1],100)))
    print('fraction of pixels rejected: %.2f%%'%(100*tot.mean()))
    h=fits.getheader(mid); h['NCOMBINE']=len(files); h['EXPTIME']=120.*len(files); n='ngc1360_stack%s.fits'%('_test' if o.test else ''); fits.writeto(n,out,h,overwrite=True); print('saved %s after %.0f s'%(n,time.time()-t0))
if __name__=='__main__': main()
