"""How much noise does the camera's readout add for different exposure lengths, from the measured sky in last night's frames?"""
import glob,numpy as np; from astropy.io import fits; from astropy.time import Time
R='/Volumes/Jiamu12/asiair_data/Dec_13_2026/**/Light_*.fit'; A=sorted(glob.glob(R,recursive=True)); out={}
for d in ('NGC 1999','IC 1472','NGC 7293'):
    f=[x for x in A if d in x]; t=np.array([Time(fits.getheader(x)['DATE-OBS']).unix for x in f]); ex=fits.getheader(f[0])['EXPTIME']; print(d,'typical time between frame starts %.1f s for %.0f s exposures'%(np.median(np.diff(t)),ex))
    for x in (f[len(f)//4],f[3*len(f)//4]):
        h=fits.getheader(x); D=fits.getdata(x).astype(float); e=h.get('EGAIN',.25); q=[(np.median(D[i::2,j::2][300:-300:3,300:-300:3])-500)*e for i,j in ((0,0),(0,1),(1,0),(1,1))]; sat=(D>=65000).sum()
        print('  EGAIN',e,h.get('BAYERPAT'),'sky electrons per pixel [4 colour positions]:',np.round(q,1),'per second',np.round(np.array(q)/ex,2),'saturated pixels',sat); out[d]=np.array(q)/ex
s=out['NGC 1999']; rn=1.5; ov=7.
for name,k in (('faintest colour',s.min()),('green',np.median(s))):
    print(name,' '.join('%ds: readout adds %.1f%% noise'%(t,100*((1+rn**2/(k*t))**.5-1)) for t in (30,60,120,180,300)))
