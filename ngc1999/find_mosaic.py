"""M 42 mosaic panels of Feb 2025: pointing, sky colour (low = duo-band), and mosaic file headers."""
import glob,os,struct,re,numpy as np; from astropy.io import fits
R='/Volumes/Jiamu11/ASIAIR_data/Mar_02_2025/'
for d in ('M42','M42_1-1','M42_2-1','M42_3-1'):
    F=sorted(f for f in glob.glob(R+d+'/*.fit') if not os.path.basename(f).startswith('._')); last=None
    for f in F:
        h=fits.getheader(f); k=(h['EXPTIME'],h['GAIN'],h['DATE-OBS'][:10],round(h.get('RA',0),1),round(h.get('DEC',0),1))
        if k!=last:
            q=fits.getdata(f,memmap=False)[1000:3000,1000:3000].astype('f4'); print(d,os.path.basename(f)[:60],*k,'wcs','CRVAL1' in h,'sky RGB',[int(np.median(v)) for v in (q[::2,::2],q[::2,1::2],q[1::2,1::2])]); last=k
for f in sorted(glob.glob(R+'M42*/*.xisf')):
    if '/._' in f: continue
    with open(f,'rb') as g: g.seek(8); n=struct.unpack('<I',g.read(4))[0]; g.seek(16); x=g.read(n).decode('utf8','ignore')
    kw=dict(re.findall(r'FITSKeyword name="(\w+)" value="([^"]*)"',x)); print(f[len(R):],'%.0f MB'%(os.path.getsize(f)/1e6),re.findall(r'geometry="([\d:]+)"',x)[:1],re.findall(r'sampleFormat="(\w+)"',x)[:1],re.findall(r'compression="([^"]*)"',x)[:1],{k:kw[k] for k in ('RA','DEC','CRVAL1','CRVAL2','CRPIX1','CRPIX2','CD1_1','CD1_2','CD2_1','CD2_2','EXPTIME','DATE-OBS') if k in kw},'PCL solution' if 'PCL:AstrometricSolution' in x else '')
