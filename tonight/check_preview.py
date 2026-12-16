"""Report where tonight's targets land in a plate-solved preview. Usage: python3 check_preview.py solved.wcs"""
import sys,warnings; warnings.filterwarnings('ignore')
from astropy.io import fits; from astropy.wcs import WCS; from astropy.coordinates import SkyCoord
h=fits.getheader(sys.argv[1]); w=WCS(h); nx,ny=h['IMAGEW'],h['IMAGEH']; c=w.pixel_to_world(nx/2,ny/2)
print('centre',c.to_string('hmsdms'),'size',nx,ny)
T={'DY Peg':'23 08 51.2 +17 12 56','quasar 2MASS J23084567+1745498':'23 08 45.67 +17 45 50.2','IC 1472':'23 09 07 +17 15 33',
'V1162 Ori':'05 32 02 -07 15 24','NGC 1999':'05 36 25 -06 42 57','TYC 5333-24-1':'05 33 45.87 -07 30 28.9','OJ 287':'08 54 48.87 +20 06 30.6'}
for n,p in T.items():
    s=SkyCoord(p,unit=('hourangle','deg')); d=c.separation(s).deg
    if d>4: print(n,'%.0f deg away'%d); continue
    x,y=[float(v) for v in w.world_to_pixel(s)]; e=min(x,y,nx-x,ny-y)
    print('%s: x %.0f y %.0f, %.1f arcmin from centre, %.0f px from nearest edge (negative = outside)'%(n,x,y,d*60,e))
