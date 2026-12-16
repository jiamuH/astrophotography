"""Independent check of photometry.py with photutils, green channel, on the 20 test frames.
Own centroids (2D Gaussian fit), exact circular apertures, sigma-clipped median sky; separate simple calibration."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.stats import SigmaClip
from photutils.aperture import CircularAperture,CircularAnnulus,ApertureStats,aperture_photometry
from photutils.centroids import centroid_sources,centroid_2dg
z=np.load('photometry_test.npz'); ids=z['ids']; G=z['cat'][:,2]; k=np.where(ids==3016425247889950080)[0][0]; m=list(z['radii']).index(4)
med=np.isfinite(z['flux'][:18,:,1,m]).all(0); sel=np.where(med&(G<11.3)&(G>8))[0]; kk=np.where(sel==k)[0][0]
n=18; P=np.full((n,len(sel)),np.nan); C=np.full((n,len(sel),2),np.nan)     # the 18 frames before the trees
for i in range(n):
    d,h=fits.getdata(z['files'][i],header=True); g=(d[0::2,1::2].astype(float)+d[1::2,0::2])/2
    x,y=WCS(h).all_world2pix(z['cat'][sel,0],z['cat'][sel,1],0,quiet=True); x,y=(x-.5)/2,(y-.5)/2
    x,y=centroid_sources(g-np.median(g),x,y,box_size=9,centroid_func=centroid_2dg); C[i]=np.column_stack([x,y])
    good=np.isfinite(x)&np.isfinite(y); pos=C[i][good]
    sky=ApertureStats(g,CircularAnnulus(pos,10,15),sigma_clip=SigmaClip(3)).median; ap=CircularAperture(pos,4.0)
    P[i,good]=aperture_photometry(g,ap,method='exact')['aperture_sum']-sky*ap.area
A=z['flux'][:n][:,sel,1,m]; off=np.hypot(*(C-z['pos'][:n][:,sel]).transpose(2,0,1)); print('stars compared',len(sel),' median centre difference %.3f binned px'%np.nanmedian(off))
D=-2.5*np.log10(P/A); D-=np.nanmedian(D,0); print('all stars, frame-to-frame difference between codes: median scatter %.4f mag'%np.nanmedian(1.4826*np.nanmedian(abs(D),0)))
def diff(F):   # plain ensemble: median of comparison stars of similar brightness, no colour or position terms
    q=-2.5*np.log10(F); q=q-np.nanmedian(q,0); c=np.ones(len(sel),bool); c[kk]=False; c&=1.4826*np.nanmedian(abs(q-np.nanmedian(q,1)[:,None]),0)<.03
    return q[:,kk]-np.nanmedian(q[:,c],1)
a,b=diff(A),diff(P); full=np.genfromtxt('v1162ori_lightcurve_test.csv',delimiter=',',names=True)['V_mag'][:n]; full=full-np.median(full); a-=np.median(a); b-=np.median(b)
print('UTC       own code  photutils  full pipeline'); 
for i in range(n): print(z['date'][i][11:19],' %7.3f  %7.3f  %7.3f'%(a[i],b[i],full[i]))
print('V1162 Ori: own minus photutils scatter %.4f, max %.4f mag'%((a-b).std(),abs(a-b).max())); print('photutils minus full pipeline scatter %.4f, max %.4f mag; correlation %.4f'%((b-full).std(),abs(b-full).max(),np.corrcoef(b,full)[0,1])); print('range own %.3f photutils %.3f full %.3f'%(np.ptp(a),np.ptp(b),np.ptp(full)))
