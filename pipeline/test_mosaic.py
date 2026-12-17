"""Test pipeline.mosaic on known data: the M96 stack cut into two overlapping panels, the second scaled by 1.2 with a sky offset and tilt
added. The mosaic should give back the original stack (compared directly, pixel by pixel, in each region).
Usage: python3 pipeline/test_mosaic.py   (writes <ROOT>/_mosaic_selftest/, removed at the end)"""
import os,shutil,subprocess,sys,numpy as np
from astropy.io import fits
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); T=os.path.join(ROOT,'_mosaic_selftest'); src=os.path.join(ROOT,'m96','m96_stack.fits')
d=fits.getdata(src).astype('f4'); h=fits.getheader(src); H,W=d.shape[1:]
cuts={'a':(0,4000),'b':(2500,W)}
for k,(x0,x1) in cuts.items():
    os.makedirs(os.path.join(T,k),exist_ok=True); p=d[:,:,x0:x1].copy()
    if k=='b': yy,xx=np.mgrid[0:H,0:x1-x0]; p=1.2*p+15+4e-3*xx-3e-3*yy
    from pipeline.astrometry import load as _load; _t,_s=_load(src); hk=h.copy(); (hk['RA'],),(hk['DEC'],)=_s((x0+x1)/2,H/2)   # header pointing = panel centre, as in a real panel stack
    fits.writeto(os.path.join(T,k,k+'_stack.fits'),p,hk,overwrite=True); shutil.copy(os.path.join(ROOT,'m96','gaia_bright.csv'),os.path.join(T,k))
r=subprocess.run([sys.executable,'-m','pipeline.mosaic','_mosaic_selftest'],cwd=ROOT,capture_output=True,text=True); print(r.stdout[-3000:],r.stderr[-2000:])
M=fits.getdata(os.path.join(T,'_mosaic_selftest_mosaic.fits')); mh=fits.getheader(os.path.join(T,'_mosaic_selftest_mosaic.fits'))
# where does the original stack's centre row land? find the shift by cross-matching the green plane at full resolution (integer search)
from pipeline.astrometry import load,plane
topix,tosky=load(src.replace('m96_stack.fits','m96_stack.fits')); ys,xs=np.mgrid[200:H-200:40,200:W-200:40]; ra,de=tosky(xs.ravel(),ys.ravel())
u,v=plane(ra,de,mh['CRVAL1'],mh['CRVAL2']); mx=-u/mh['CDELT2']*1+mh['CRPIX1']-1; my=v/mh['CDELT2']+mh['CRPIX2']-1
from scipy.ndimage import map_coordinates
for name,sel in (('only panel a',xs.ravel()<2400),('overlap',(xs.ravel()>2700)&(xs.ravel()<3800)),('only panel b',xs.ravel()>4200)):
    o=d[1][ys.ravel()[sel],xs.ravel()[sel]]; m=map_coordinates(np.nan_to_num(M[1]),[my[sel],mx[sel]],order=1)
    bright=o>np.percentile(o,99); print('%-13s %5d points: mosaic minus original, sky median %+.2f, spread %.2f; bright pixels ratio %.3f'%(name,sel.sum(),np.median(m-o),1.4826*np.median(abs(m-o-np.median(m-o))),np.median(m[bright]/o[bright])))
for k,(x0,x1) in cuts.items():
    t_,s_=load(os.path.join(T,k,k+'_stack.fits')); gy,gx=np.mgrid[100:H-100:200,100:x1-x0-100:200]; px,py=t_(*tosky(gx.ravel()+x0,gy.ravel()))
    e=np.hypot(px-gx.ravel(),py-gy.ravel()); print('panel %s sky map against the full stack: median %.2f px, 95th percentile %.2f px, largest %.2f px'%(k,np.median(e),np.percentile(e,95),e.max()))
shutil.rmtree(T)
