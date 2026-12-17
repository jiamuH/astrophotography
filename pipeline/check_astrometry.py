"""Independent check of a stack's sky->pixel map: centroid each Gaia star (G 9-13) in the green plane near where the map puts it, and report
the map's error by region of the frame. Usage: python3 pipeline/check_astrometry.py STACK.fits"""
import sys,os,csv,numpy as np
from astropy.io import fits
from pipeline.astrometry import load
p=sys.argv[1]; g=np.nan_to_num(fits.getdata(p)[1].astype('f4')); H,W=g.shape; topix,tosky=load(p)
G=np.array([[float(v) for v in r] for r in list(csv.reader(open(os.path.join(os.path.dirname(os.path.abspath(p)),'gaia_bright.csv'))))[1:]])
G=G[(G[:,2]>9)&(G[:,2]<13)]; x,y=topix(G[:,0],G[:,1]); out=[]
for xx,yy in zip(x,y):
    xi,yi=int(round(xx)),int(round(yy))
    if not (30<xi<W-30 and 30<yi<H-30): continue
    t=g[yi-20:yi+21,xi-20:xi+21]; t=t-np.median(t); j=np.unravel_index(np.argmax(t),t.shape)
    if t[j]<200 or t[j]>40000: continue
    s=t[j[0]-4:j[0]+5,j[1]-4:j[1]+5].clip(0)
    if s.shape!=(9,9): continue
    Y,X=np.mgrid[-4:5,-4:5]; cy,cx=(s*Y).sum()/s.sum()+j[0]-20+yi,(s*X).sum()/s.sum()+j[1]-20+xi; out.append((xx,yy,cx-xx,cy-yy))
o=np.array(out); e=np.hypot(o[:,2],o[:,3])
for lo in range(0,W,W//4): k=(o[:,0]>=lo)&(o[:,0]<lo+W//4); print('x %4d-%4d: %3d stars, map error median %.2f px, largest %.2f px'%(lo,lo+W//4,k.sum(),np.median(e[k]) if k.any() else np.nan,e[k].max() if k.any() else np.nan))
