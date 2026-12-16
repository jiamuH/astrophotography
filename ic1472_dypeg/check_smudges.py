"""Faint smudges without a circle in plots/field_rcastro_test.png, beside the Legacy Survey -> plots/smudges_check.png"""
import urllib.request,io,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from astropy.io import fits; from astropy.wcs import WCS; from PIL import Image
w=WCS(fits.getheader('stack_field.fits')).celestial; x0,y0=map(int,w.all_world2pix(347.31,18.2,0)); t=np.array(Image.open('plots/field_rcastro_test.png')); ny=t.shape[0]; rows=[[c.strip() for c in l.split('\t')] for l in open('pgc.tsv') if l[:1].isdigit()]
from astropy.coordinates import SkyCoord; cat=SkyCoord([r[1]+' '+r[2] for r in rows],unit=('hourangle','deg')); f,a=plt.subplots(2,4,figsize=(16,8))
for k,(x,y) in enumerate(((545,545),(703,527),(1018,515),(1405,1283))):
    r,d=w.all_pix2world(x0-900+x,y0-650+ny-1-y,0); s=cat.separation(SkyCoord(r,d,unit='deg')).arcsec; print('smudge %d: RA %.5f Dec %+.5f, nearest HyperLEDA galaxy PGC %s at %.0f arcsec'%(k+1,r,d,rows[s.argmin()][0],s.min()))
    R=29; q=t[max(0,y-R):y+R+1,x-R:x+R+1]; a[0,k].imshow(q); a[1,k].imshow(Image.open(io.BytesIO(urllib.request.urlopen('https://www.legacysurvey.org/viewer/cutout.jpg?ra=%.5f&dec=%.5f&layer=ls-dr9&pixscale=0.3&size=400'%(r,d),timeout=40).read())))
    for b in a[:,k]: b.axis('off')
plt.subplots_adjust(0,0,1,1,.01,.01); f.savefig('plots/smudges_check.png',dpi=100)
