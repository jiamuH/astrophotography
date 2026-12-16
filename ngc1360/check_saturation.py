"""Is the saturation in the raw data or from the stretch? Peaks of the central star and of all bright stars, raw frames and stack."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np,glob; from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import label,maximum_filter
F=sorted(glob.glob('/Volumes/Jiamu12/asiair_data/Dec_12_2026/Plan/Light/NGC 1360/Light*.fit'))
im,h=fits.getdata('ngc1360_stack.fits',header=True); w=WCS(h,naxis=2); x,y=[int(v) for v in w.all_world2pix(53.311,-25.871,0)]
s=im[:,y-25:y+26,x-25:x+26]; print('central star stack peak R,G,B',s.max((1,2)).round())
for f in F[::11]:
    d=fits.getdata(f); c=d[y-40:y+41,x-40:x+41]; n=label(d>=65000,np.ones((3,3)))[1]; print(f[-28:-9],'raw central star peak',c.max(),' frame max',d.max(),' saturated pixels',(d>=65000).sum(),' saturated stars',n)
G=im[1]; pk=(G==maximum_filter(G,15))&(G>200); v=im.max(0)[pk]; print('stars found',pk.sum(),' above 9000 (white in my stretch)',(v>9000).sum(),' above 60000',(v>60000).sum())
from PIL import Image; e=np.array(Image.open('plots/ngc1360_full.png')); m=e[y-12-25:y-12+26,x-12-25:x-12+26]; print('central star in picture: pixels at 255 in all colours',(m.min(-1)==255).sum(),'brightest',m.reshape(-1,3).max(0))
