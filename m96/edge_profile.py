"""Background against distance from the frame edge (median over the four sides, 500 px kept clear of the corners) for starless images. Usage: python3 edge_profile.py A.fits B.fits ..."""
import sys,os,numpy as np; from astropy.io import fits
print('%-22s'%'distance [px]:',' '.join('%7s'%t for t in ('0-16','16-32','32-64','64-128','128-256','256-512','512-1k')))
for p in sys.argv[1:]:
    a=fits.getdata(p).astype('f4').mean(0)*1e5-300; a-=np.median(a); out=[]
    for d0,d1 in ((0,16),(16,32),(32,64),(64,128),(128,256),(256,512),(512,1024)):
        out.append(np.nanmedian(np.concatenate([a[d0:d1,500:-500].ravel(),a[-d1:a.shape[0]-d0,500:-500].ravel(),a[500:-500,d0:d1].ravel(),a[500:-500,-d1:a.shape[1]-d0].ravel()])))
    print('%-22s'%os.path.basename(p)[:22],' '.join('%+7.2f'%v for v in out))
