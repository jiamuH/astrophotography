"""Quality of the 60 s gain 100 NGC 1999 frames, and fit of the 60 s master dark."""
import warnings; warnings.filterwarnings('ignore')
import sys,glob,numpy as np; sys.path[:0]=['../quasar_photo','../neptune_stack']; from astropy.io import fits; from xisf_reader import read_xisf; from stack_neptune import debayer,detect
from scipy.ndimage import median_filter
B='/Volumes/Jiamu12/asiair_data/'; F=sorted(glob.glob(B+'Dec_13_2026/Plan/Light/NGC 1999/Light*.fit')); bias=read_xisf(B+'Calibration_data/Bias/Masterbias_gain100.xisf')[0][0]*65535
hd,at=read_xisf(B+'Calibration_data/Dark/masterdark_60s.xisf',header_only=True); import re; print('dark file:',{k:v for k,v in re.findall(r'FITSKeyword name="(\w+)" value="([^"]*)"',hd) if k in('GAIN','EXPTIME','CCD-TEMP','SET-TEMP','DATE-OBS','OFFSET','INSTRUME')}, re.findall(r'(?:GAIN|Gain|CCD-TEMP|DATE-OBS)[^>]{0,80}',hd)[:6])
dark=read_xisf(B+'Calibration_data/Dark/masterdark_60s.xisf')[0][0]*65535; print('levels: bias %.1f dark %.1f'%(np.median(bias),np.median(dark)))
for f in F[::12]+[F[-1]]:
    h=fits.getheader(f); d=fits.getdata(f).astype('f4'); g=d[0::2,1::2]-500; s=detect(debayer(d[1000:3200,2000:4400])[1]-np.median(g)-500,400); print(f[-34:-4],h['DATE-OBS'][11:19],h['EXPTIME'],h['GAIN'],'T %.1f'%h['CCD-TEMP'],'sky RGB',[int(np.median(d[i::2,j::2]))-500 for i,j in((0,0),(0,1),(1,1))],'noise %.1f'%(1.4826*np.median(abs(np.diff(g[700:1500,800:2400],axis=1)))/2**.5),'stars',len(s),'bright flux %.0f'%np.median(s[:30,2]),'saturated px',int((d>65000).sum()))
G=[fits.getdata(f).astype('f4') for f in F[80:90]]; a=np.median(G,0)[0::2,1::2]; hp=lambda q:q-median_filter(q,(1,9)); c=np.s_[900:1700,400:2900]
A=hp(a)[c]
for n,q in (('dark',dark),('bias',bias)):
    z=hp(q[0::2,1::2].astype('f4'))[c]; hot=z>40; k=abs(z)<15; print(n,'match in normal pixels %.3f; %d hot pixels, their excess in lights / in %s: %.2f'%(np.corrcoef(A[k&(abs(A)<60)],z[k&(abs(A)<60)])[0,1],hot.sum(),n,np.median(A[hot]/z[hot]) if hot.any() else np.nan)); x=np.median(a[900:],0)-median_filter(np.median(a[900:],0),31); y=np.median(q[0::2,1::2][900:],0); y=y-median_filter(y,31); print('   column pattern match %.2f'%np.corrcoef(x,y)[0,1],'rms lights %.2f %s %.2f'%(x.std(),n,y.std()))
