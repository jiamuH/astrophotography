"""Where does the light of HH 1 and HH 2 go in each RC-Astro step? Red and green counts in a 6-pixel-radius circle, sky from a ring around it."""
import numpy as np; from astropy.io import fits
I={n:fits.getdata('rcastro/%s.fits'%n)*120000.-200 for n in ('0_linear','1_sharp','2_denoised','3_starless')}
from scipy.ndimage import gaussian_filter
x0,y0=2500,1650; g=gaussian_filter(I['0_linear'][0],1.5)
# the knots, located as red peaks in the plain stack below NGC 1999
X0,Y0=3110,2080; q=(g-gaussian_filter(I['0_linear'][1],1.5))[Y0:Y0+130,X0:X0+80]; pk=[]
for _ in range(3): i,j=np.unravel_index(q.argmax(),q.shape); pk.append((X0+j,Y0+i)); q[max(i-8,0):i+9,max(j-8,0):j+9]=-9
for x,y in pk:
    Y,X=np.mgrid[y-16:y+17,x-16:x+17]; R=np.hypot(X-x,Y-y); print('red knot at',x,y)
    for n,d in I.items(): s=d[:,Y,X]; f=[(c[R<6]-np.median(c[(R>10)&(R<16)])).sum() for c in s]; print('   %-11s red %.1f green %.1f blue %.1f   red peak %.2f'%(n,*f,s[0][R<6].max()))
