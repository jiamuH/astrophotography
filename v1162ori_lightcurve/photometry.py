"""Measure V1162 Ori and all Gaia stars with G<12.5 in every NGC 1999 frame.
Each 2x2 RGGB cell becomes one red/green/blue pixel (4.1 arcsec). Saves photometry.npz.
With --night, dark or zero level is subtracted and the new master flat applied; saves photometry_night1.npz or photometry_night2.npz.
Usage: python3 photometry.py [--night 1|2] [--every N] [--workers N]"""
import warnings; warnings.filterwarnings('ignore')
import sys,argparse,glob,time,functools,numpy as np
from concurrent.futures import ProcessPoolExecutor
from astropy.io import fits
from astropy.wcs import WCS
D='/Volumes/Jiamu12/asiair_data/Dec_12_2026/Plan/Light/NGC 1999/'
FILES=sorted(glob.glob(D+'Light*.fit')); RADII=(3,4,5,6,8); TARGET=3016425247889950080
FOLDER={1:D,2:'/Volumes/Jiamu12/asiair_data/Dec_13_2026/Plan/Light/NGC 1999/'}; DARK='/Volumes/Jiamu12/asiair_data/Calibration_data/Dark/masterdark_60s.xisf'; FLAT='../calibration/masterflat_rgb_dec12_26.fits'
@functools.lru_cache(1)
def calibration(night):
    """Dark (night 1 has none at gain 0: constant zero level), flat, positions of hot pixels."""
    flat=fits.getdata(FLAT).astype('f4')
    if night==1: return np.float32(500),flat,None
    sys.path.insert(0,'../quasar_photo'); from xisf_reader import read_xisf; from scipy.ndimage import median_filter
    dark=(read_xisf(DARK)[0][0]*65535).astype('f4'); y,x=np.where(abs(dark-median_filter(dark,(1,5)))>60); k=(x>1)&(x<dark.shape[1]-2)&(y>1)&(y<dark.shape[0]-2); return dark,flat,(y[k],x[k])
def catalogue():
    rows=[]
    for l in open('gaia_stars.tsv'):
        p=l.rstrip('\n').split('\t')
        if p[0].strip().isdigit() and len(p)>=6:
            try: rows.append((int(p[0]),*[float(v) for v in p[1:6]],(p[6].strip() if len(p)>6 else '')=='VARIABLE'))
            except ValueError: pass
    return (np.array([r[0] for r in rows]),np.array([r[1:] for r in rows],float))
def centroid(im,x,y,h):
    """Iterated flux-weighted centroid on a background-subtracted box; NaN if it fails."""
    for _ in range(4):
        if not(np.isfinite(x) and np.isfinite(y)): return np.nan,np.nan
        i,j=int(round(y)),int(round(x))
        if i<h or j<h or i+h>=im.shape[0] or j+h>=im.shape[1]: return np.nan,np.nan
        c=im[i-h:i+h+1,j-h:j+h+1]; c=(c-np.median(c)).clip(0); Y,X=np.mgrid[i-h:i+h+1,j-h:j+h+1]
        s=c.sum()
        if s<=0: return np.nan,np.nan
        x,y=(c*X).sum()/s,(c*Y).sum()/s
    return x,y
def job(a):
    f,radec,fallback,night=a; d,h=fits.getdata(f,header=True); raw=d
    if night:
        dark,flat,hot=calibration(night); d=(d.astype('f4')-dark)/flat
        if hot: y_,x_=hot; d[y_,x_]=np.median([d[y_-2,x_],d[y_+2,x_],d[y_,x_-2],d[y_,x_+2]],0)
    c=np.stack([d[0::2,0::2].astype('f4'),(d[0::2,1::2].astype('f4')+d[1::2,0::2])/2,d[1::2,1::2].astype('f4')])
    pk=np.maximum(np.maximum(raw[0::2,0::2],raw[1::2,1::2]),np.maximum(raw[0::2,1::2],raw[1::2,0::2]))
    solved='CRVAL1' in h; w=WCS(h if solved else fits.getheader(fallback)); x,y=w.all_world2pix(radec[:,0],radec[:,1],0,quiet=True); x,y=(x-.5)/2,(y-.5)/2
    n=len(x); R=15; flux=np.full((n,3,len(RADII)),np.nan); peak=np.full(n,np.nan); pos=np.full((n,2),np.nan); sky=np.full((n,3),np.nan); noise=sky.copy(); width=np.full(n,np.nan)
    for k in range(n):
        if not(20<x[k]<c.shape[2]-20 and 20<y[k]<c.shape[1]-20): continue
        u,v=centroid(c[1],x[k],y[k],4)
        if not np.hypot(u-x[k],v-y[k])<4: continue
        i,j=int(round(v)),int(round(u))
        if i<R or j<R or i+R>=c.shape[1] or j+R>=c.shape[2]: continue
        s=(slice(i-R,i+R+1),slice(j-R,j+R+1)); Y,X=np.mgrid[i-R:i+R+1,j-R:j+R+1]; r=np.hypot(X-u,Y-v); ann=(r>10)&(r<15)
        pos[k]=u,v; peak[k]=pk[s][r<4].max()
        for q in range(3):
            t=c[q][s]; b=np.median(t[ann]); sd=1.4826*np.median(abs(t[ann]-b)); g=ann&(abs(t-b)<3*sd); b=t[g].mean(); sky[k,q]=b; noise[k,q]=sd
            for m,ra in enumerate(RADII): flux[k,q,m]=((t-b)*np.clip(ra+.5-r,0,1)).sum()
        t=(c[1][s]-sky[k,1]); g=r<5; width[k]=2.355*np.sqrt(max((t*r**2)[g].sum()/t[g].sum()/2,0))
    return h['DATE-OBS'],solved,flux,peak,pos,sky,noise,width
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--night',type=int,default=0,choices=(0,1,2),help='0: 12 December without flat, as before'); p.add_argument('--every',type=int,default=1); p.add_argument('--workers',type=int,default=4); o=p.parse_args()
    ids,cat=catalogue(); FILES=sorted(glob.glob(FOLDER[o.night or 1]+'Light*.fit')); files=FILES[::o.every]; good=FILES[0]; t0=time.time(); R=[]
    with ProcessPoolExecutor(o.workers) as ex:
        for i,r in enumerate(ex.map(job,[(f,cat[:,:2],good,o.night) for f in files])):
            R.append(r)
            if (i+1)%20==0 or i+1==len(files): print('%d of %d frames, %.0f s'%(i+1,len(files),time.time()-t0),flush=True)
    out='photometry%s%s.npz'%('_night%d'%o.night if o.night else '','' if o.every==1 else '_test')
    np.savez(out,ids=ids,cat=cat,radii=RADII,files=files,date=[r[0] for r in R],solved=[r[1] for r in R],**{k:np.stack([r[i] for r in R]) for i,k in enumerate(('flux','peak','pos','sky','noise','width'),2)}); print('saved',out)
