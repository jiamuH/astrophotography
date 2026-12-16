"""List the IC 2423 frames of 12/13 December 2026: exposure settings, times, and sky level of a sample."""
import glob,collections,numpy as np
from astropy.io import fits
F=sorted(glob.glob('/Volumes/Jiamu12/asiair_data/**/*2423*.fit',recursive=True)); print(len(F),'files')
for d,n in collections.Counter(f.rsplit('/',1)[0] for f in F).items(): print(n,d)
for f in F[::max(1,len(F)//12)]+F[-1:]:
    h=fits.getheader(f); d=fits.getdata(f).astype('f4'); print(f.split('/')[-1],h['EXPTIME'],'gain',h['GAIN'],'offset',h.get('OFFSET'),'temp',h.get('CCD-TEMP'),h.get('DATE-OBS'),'ra %.3f dec %.3f'%(h['RA'],h['DEC']),'sky median',[float(np.median(d[a::2,b::2])) for a,b in ((0,0),(0,1),(1,1))],'pier',h.get('PIERSIDE'))
