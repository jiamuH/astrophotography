"""List the settings and quick quality numbers of every frame in a folder. Usage: python3 asiair_headers.py FOLDER"""
import sys,glob,os,numpy as np; from astropy.io import fits
for f in sorted(glob.glob(os.path.join(glob.escape(sys.argv[1]),'*.fit'))):
    h=fits.getheader(f); d=fits.getdata(f,memmap=False)[1000:3000,2000:4000].astype('f4')
    print(h['DATE-OBS'][5:19],h['EXPTIME'],'gain',h['GAIN'],'T',round(h['CCD-TEMP'],1),'set',h.get('SET-TEMP'),'rot',h.get('ROTATOR'),'RADEC %.2f %.2f'%(h.get('RA',0),h.get('DEC',0)),h.get('FILTER'),'median RGB',[int(np.median(q)) for q in (d[::2,::2],d[::2,1::2],d[1::2,1::2])],'wcs','CRVAL1' in h)
