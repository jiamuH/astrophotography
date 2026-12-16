"""List every folder on the drive with frames near NGC 1999: pointing, exposure, date, filter note, sky colour."""
import glob,os,collections,numpy as np; from astropy.io import fits
R='/Volumes/Jiamu12/asiair_data/'; G=collections.defaultdict(list)
for d in ('sorted_data/IC434','Jan_17_2026/IC434','Jan_17_2026/Orian-head','sorted_data/M78','Dec_12_2026/Plan/Light/M 42','Dec_12_2026/Plan/Light/NGC 1999','Jan_17_2026/SH2-126','Dec_12_2026/Plan/Light/C 77'):
    for f in sorted(glob.glob(R+glob.escape(d)+'/**/*.fit*',recursive=True)):
        if os.path.basename(f).startswith('._'): continue
        try: h=fits.getheader(f)
        except Exception: continue
        k=(d,os.path.basename(f).split('_2')[0][:30],str(h.get('DATE-OBS'))[:10],h.get('EXPTIME'),h.get('GAIN'),h.get('FILTER'),h.get('TELESCOP'),h.get('FOCALLEN'),h.get('INSTRUME'),round(h.get('RA',0),1),round(h.get('DEC',0),1)); G[k].append(f)
for k,v in G.items():
    d=fits.getdata(v[len(v)//2],memmap=False)
    if d.ndim==2: d=d[1000:3000,1000:3000].astype('f4'); c=[int(np.median(q)) for q in (d[::2,::2],d[::2,1::2],d[1::2,1::2])]
    else: c=d.shape
    print(len(v),*k,'sky RGB',c)
