"""Stretch the starless image and the stars separately and recombine -> plots/ngc1360_rcastro_*.png and 16-bit TIFF.
Options: --soft (smaller = brighter faint parts), --star-soft (larger = smaller, dimmer stars), --saturation, --black"""
import warnings; warnings.filterwarnings('ignore')
import argparse,numpy as np,tifffile; from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import gaussian_filter; from PIL import Image
ap=argparse.ArgumentParser(); ap.add_argument('--soft',type=float,default=7); ap.add_argument('--star-soft',type=float,default=60); ap.add_argument('--saturation',type=float,default=1.3); ap.add_argument('--black',type=float,default=.07); o=ap.parse_args()
PED,FULL=500.,66000.; wb=np.array([1.386,1.,1.802],'f4')[:,None,None]   # white balance from process_ngc1360.py (540 Gaia stars)
R=lambda n:fits.getdata('rcastro/%s.fits'%n).astype('f4')*FULL-PED
full=R('2_denoised'); less=R('3_starless'); stars=(full-less).clip(0); hot=np.clip(3*gaussian_filter((full.max(0)>45000).astype('f4'),2),0,1); del full
less=(less-np.median(less,(1,2),keepdims=True))*wb; stars*=wb
def stretch(c,soft,top,sat,blur,floor,white=0):
    L=c.mean(0); C=np.stack([gaussian_filter(q,blur) for q in c]); M=C.mean(0); r=1+((C+floor)/(M+floor).clip(floor/2)-1)*sat*(1-white); r=r.clip(0,3)
    return np.arcsinh(L.clip(-.5*soft)/soft)/np.arcsinh(top/soft)*r
a=o.black+(1-o.black)*stretch(less,o.soft,2500,o.saturation,2,3); b=stretch(stars,o.star_soft,60000,.9,2.5,15,hot)
for q in (a,b):
    k=q.max(0); q/=np.maximum(k,1)
rgb=(1-(1-a.clip(0,1))*(1-b.clip(0,1))).transpose(1,2,0); e=(rgb*255+.5).astype('u1'); P='plots/ngc1360_rcastro_'
Image.fromarray(e).save(P+'full.png'); Image.fromarray((a.clip(0,1).transpose(1,2,0)*255+.5).astype('u1')).save(P+'starless.png'); tifffile.imwrite('ngc1360_rcastro_16bit.tif',(rgb*65535).astype('u2'),photometric='rgb')
w=WCS(fits.getheader('ngc1360_stack.fits'),naxis=2)
for n,r,d in (('closeup',53.311,-25.871),('ngc1398',54.723,-26.338)):
    x,y=[int(v)-14 for v in w.all_world2pix(r,d,0)]; x=max(x,450); y=min(y,e.shape[0]-300); q=Image.fromarray(e[y-300:y+300,x-450:x+450]); q.resize((2700,1800),Image.LANCZOS).save(P+n+'.png')
