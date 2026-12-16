"""Peak counts, saturation flags and the star/starless split at the galaxy nuclei (positions found as the brightest pixel near the given full-picture position)."""
import numpy as np; from astropy.io import fits
im=fits.getdata('m96_stack.fits'); sat=np.load('rcastro/saturated.npy'); FULL,PED=1e5,300.
rd=lambda n:fits.getdata('rcastro/%s.fits'%n).astype('f4')*FULL-PED; lin,less=rd('0_linear'),rd('3_starless')
for n,(x,y) in {'M96':(2772,2452),'M95':(4002,2432),'M105':(2092,1272),'NGC 3384':(1885,1232)}.items():
    g=np.nan_to_num(im[1,y-40:y+40,x-40:x+40]); j,i=np.unravel_index(g.argmax(),g.shape); Y,X=y-40+j,x-40+i
    print('%-9s peak R,G,B %s  saturated pixels within 10 px %d  linear G %.0f, starless G %.0f at the peak; starless/linear at 3, 6, 10 px: %s'%(n,np.round(im[:,Y,X]),sat[Y-10:Y+11,X-10:X+11].sum(),lin[1,Y,X],less[1,Y,X],[round(float(less[1,Y,X+r]/lin[1,Y,X+r]),2) for r in (3,6,10)]))
