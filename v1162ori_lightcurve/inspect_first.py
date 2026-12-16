"""Check header, coverage and saturation around V1162 Ori in a few frames."""
import warnings; warnings.filterwarnings('ignore')
import glob,time,numpy as np
from astropy.io import fits
D='/Volumes/Jiamu12/asiair_data/Dec_12_2026/Plan/Light/NGC 1999/'
F=sorted(glob.glob(D+'Light*.fit')); print(len(F)); print(repr(fits.getheader(F[0])))
for f in (F[0],F[125],F[250],F[375],F[-1]):
    t=time.time(); d=fits.getdata(f); h=fits.getheader(f)
    print(h['DATE-OBS'],d.shape,d.max(),'saturated px',(d>=65000).sum(),'median',np.median(d),'temp',h.get('CCD-TEMP'),h.get('CRVAL1'),h.get('CRVAL2'),'read %.1fs'%(time.time()-t))
