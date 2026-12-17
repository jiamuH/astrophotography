"""Star shape in each raw frame, to find trailed or blurred frames: width (full width at half maximum, full-resolution pixels), roundness (short axis / long axis)
and the direction of the long axis, from bright unsaturated stars in one of the two green pixels of each 2x2 cell (no calibration needed).
Width is the median over stars. Roundness and direction come from the stars' elongations averaged as vectors (amount and direction), so
the random elongation that the pixel grid gives each undersampled star cancels, while a trail (the same direction for every star) adds up.
Averaging the two green pixels is avoided: they are diagonal neighbours, which smears every star along one diagonal.
  python3 -m pipeline.quality "M 96"          every frame of the target (same folder search as pipeline.stack), saved to <name>/frame_quality.csv
Options: --nights, --folder, --workers"""
import os,csv,argparse,numpy as np
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits; from scipy.ndimage import maximum_filter,median_filter
from . import ROOT
from .stack import find,frames,norm

def shape(f,n=150):
    d=fits.getdata(f).astype('f4'); g=d[0::2,1::2].copy(); g-=median_filter(g[::8,::8],5).repeat(8,0).repeat(8,1)[:g.shape[0],:g.shape[1]]
    s=1.4826*np.median(abs(g-np.median(g))); H,W=g.shape
    pk=(g==maximum_filter(g,15))&(g>30*s)&(g<20000); y,x=np.where(pk); k=(x>20)&(x<W-20)&(y>20)&(y<H-20); y,x=y[k],x[k]; o=np.argsort(-g[y,x])[:n]
    Y,X=np.mgrid[-7:8,-7:8]; R=[]
    for yy,xx in zip(y[o],x[o]):
        t=g[yy-7:yy+8,xx-7:xx+8]; t=t-np.median(np.r_[t[0],t[-1],t[:,0],t[:,-1]]); w=t*(t>.1*t.max())
        if w.sum()<=0: continue
        w=w/w.sum(); my,mx=(w*Y).sum(),(w*X).sum(); a=(w*(X-mx)**2).sum(); b=(w*(Y-my)**2).sum(); c=(w*(X-mx)*(Y-my)).sum()
        e=np.linalg.eigvalsh([[a,c],[c,b]]).clip(1e-6); R.append((2.355*np.sqrt(e.mean())*2,(a-b)/(a+b),2*c/(a+b)))
    R=np.array(R); chi=np.nanmedian(R[:,1])+1j*np.nanmedian(R[:,2])      # elongation vector of the frame (median of each component over stars)
    ang=np.degrees(.5*np.angle(chi)); rnd=np.sqrt((1-abs(chi))/(1+abs(chi)))   # axis ratio of a star with that elongation
    return dict(frame=os.path.basename(f),date=fits.getheader(f)['DATE-OBS'][:19],stars=len(R),width=float(np.nanmedian(R[:,0])),roundness=float(rnd),angle=float(ang))

def measure(F,workers=8):
    with ThreadPoolExecutor(workers) as ex: return list(ex.map(shape,F))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter); a=ap.add_argument
    a('target',nargs='?'); a('--folder',action='append'); a('--nights',nargs='+'); a('--workers',type=int,default=8); o=ap.parse_args()
    folders=o.folder or find(o.target); F,H=frames(folders,o.nights); Q=measure(F,o.workers)
    name=norm(o.target or os.path.basename(folders[0])); out=os.path.join(ROOT,name,'frame_quality.csv'); os.makedirs(os.path.dirname(out),exist_ok=True)
    with open(out,'w',newline='') as f: w=csv.DictWriter(f,list(Q[0])); w.writeheader(); w.writerows(Q)
    for q in Q: print('%s  %s  %3d stars  width %.2f px  roundness %.2f  long axis %4.0f deg'%(q['frame'][-30:-4],q['date'][5:16],q['stars'],q['width'],q['roundness'],q['angle']))
    print('saved',out)
