"""Check calibration files against the light frames, and the sky level and pointing of each frame."""
import warnings; warnings.filterwarnings('ignore')
import glob,re,numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from xisf_reader import read_xisf
B='/Volumes/Jiamu12/asiair_data/'
for p in ('Dark/masterdark_300s_dec10_24','Dark/masterdark_300s_oct30_24','Bias/Masterbias_gain100'):
    h,at=read_xisf(B+'Calibration_data/'+p+'.xisf',True); d,_=read_xisf(B+'Calibration_data/'+p+'.xisf')
    print(p,at['geometry'],at['sampleFormat'],at.get('bounds')); print('  ',re.findall(r'<FITSKeyword name="(GAIN|EXPTIME|EXPOSURE|CCD-TEMP|SET-TEMP|OFFSET|INSTRUME|BAYERPAT)" value="([^"]*)"',h))
    d=d[0]*65535; print('   median ADU %.1f, pixels >100 ADU above median: %d'%(np.median(d),(d>np.median(d)+100).sum()))
for f in sorted(glob.glob(B+'Dec_12_2026/Autorun/Light/J0341p1720/Light*.fit')):
    h=fits.getheader(f); d=fits.getdata(f)[1000:3000,2000:4000].astype(float); x,y=WCS(h).all_world2pix(55.46321304,17.34716435,0)
    print(f[-8:-4],'R,G,B sky ADU',np.median(d[0::2,0::2]),np.median(d[0::2,1::2]),np.median(d[1::2,1::2]),'quasar pixel %.1f %.1f'%(x,y))
