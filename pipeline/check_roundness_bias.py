"""Is the measured star elongation in pipeline.quality caused by averaging the two diagonal green pixels? Measures the same frames three ways:
both greens averaged (as quality.shape does), the first green only, and the second green only. A real elongation (tracking, optics) shows
in all three; a sampling artefact of the averaging shows only in the first.
Usage: python3 pipeline/check_roundness_bias.py FRAME [FRAME ...]"""
import sys,numpy as np
from astropy.io import fits
from scipy.ndimage import maximum_filter,median_filter
def shape(g,n=150):
    g=g-median_filter(g[::8,::8],5).repeat(8,0).repeat(8,1)[:g.shape[0],:g.shape[1]]; s=1.4826*np.median(abs(g-np.median(g))); H,W=g.shape
    pk=(g==maximum_filter(g,15))&(g>30*s)&(g<20000); y,x=np.where(pk); k=(x>20)&(x<W-20)&(y>20)&(y<H-20); y,x=y[k],x[k]; o=np.argsort(-g[y,x])[:n]
    Y,X=np.mgrid[-7:8,-7:8]; R=[]
    for yy,xx in zip(y[o],x[o]):
        t=g[yy-7:yy+8,xx-7:xx+8]; t=t-np.median(np.r_[t[0],t[-1],t[:,0],t[:,-1]]); w=t*(t>.1*t.max())
        if w.sum()<=0: continue
        w=w/w.sum(); my,mx=(w*Y).sum(),(w*X).sum(); a=(w*(X-mx)**2).sum(); b=(w*(Y-my)**2).sum(); c=(w*(X-mx)*(Y-my)).sum()
        e=np.linalg.eigvalsh([[a,c],[c,b]]).clip(1e-6); R.append((2.355*np.sqrt(e.mean())*2,np.sqrt(e[0]/e[1]),np.degrees(.5*np.arctan2(2*c,a-b))))
    R=np.array(R); ang=np.degrees(.5*np.angle(np.mean(np.exp(2j*np.radians(R[:,2])))))
    return np.median(R[:,0]),np.median(R[:,1]),ang
for f in sys.argv[1:]:
    d=fits.getdata(f).astype('f4'); g1,g2=d[0::2,1::2],d[1::2,0::2]
    out=[shape((g1+g2)/2),shape(g1.copy()),shape(g2.copy())]
    print(f.split('_Bin1_')[1][:15]+'  '+'   '.join('%s: width %.2f roundness %.2f angle %4.0f'%(n,*r) for n,r in zip(('averaged','first green','second green'),out)),flush=True)
