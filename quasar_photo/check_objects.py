"""Report pixel position and signal for catalogue stars and galaxies."""
import warnings; warnings.filterwarnings('ignore')
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table
from PIL import Image
w=WCS(fits.getheader('IMG_3955.wcs'),naxis=2)
im=np.array(Image.open('/Users/jiamuh/Downloads/IMG_3955.JPG').convert('RGB')).astype(float).mean(2); H,W=im.shape
def ph(a,b,r=4):
    i,j=int(round(b)),int(round(a)); c=im[i-22:i+23,j-22:j+23]; Y,X=np.mgrid[i-22:i+23,j-22:j+23]; R=np.hypot(X-a,Y-b)
    return (c[R<=r]-np.median(c[(R>10)&(R<21)])).sum()
rng=np.random.default_rng(0)
for f in ('stars.csv','galaxies.csv'):
    print(f)
    for s in Table.read(f,format='ascii.csv'):
        x,y=map(float,w.all_world2pix(s['ra'],s['dec'],0))
        if not(30<x<W-30 and 30<y<H-30): continue
        b=np.array([ph(min(max(x+u,30),W-31),min(max(y+v,30),H-31)) for u,v in rng.uniform(-150,150,(400,2))]); m=np.median(b); sg=1.4826*np.median(abs(b-m))
        print(*list(s)[:1],*[str(v) for v in list(s)[3:]],'| %.0f %.0f S/N %.1f'%(x,y,(ph(x,y)-m)/sg))
