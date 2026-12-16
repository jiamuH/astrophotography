"""Brightness and colour outward from bright stars: stack, star layer, nebula layer, finished picture."""
import sys,numpy as np; from astropy.io import fits; from PIL import Image; from scipy.ndimage import gaussian_filter
Image.MAX_IMAGE_PIXELS=None; R=lambda n:fits.getdata('rcastro/%s.fits'%n)*120000.-200; wb=np.load('rcastro/white.npy')
P=np.asarray(Image.open('plots/ngc1999_full.png')).astype(float).transpose(2,0,1); lin,den,less=[R(n)*wb for n in ('0_linear','2_denoised','3_starless')]
for n,x,y in (('iota Orionis',3190,588),('HD 37481',2118,2033),('49 Orionis',2275,3136),('HD 37209',2765,966)):
    c=gaussian_filter(den[1,y-40:y+40,x-40:x+40],2); i,j=np.unravel_index(c.argmax(),c.shape); y,x=y-40+i,x-40+j; Y,X=np.mgrid[-80:81,-80:81]; r=np.hypot(X,Y); s=np.s_[:,y-80:y+81,x-80:x+81]
    print('\n%s at %d %d\nradius | stack R G B | starless R G B | star layer R G B | picture R G B'%(n,x,y))
    for a,b in ((0,2),(2,4),(4,6),(6,8),(8,10),(10,12),(12,14),(14,17),(17,20),(20,25),(25,30),(30,40),(40,60),(60,80)):
        k=(r>=a)&(r<b); f=lambda q:' '.join('%8.1f'%np.median(v[k]) for v in q[s]); print('%2d-%2d |%s |%s |%s |%s'%(a,b,f(lin),f(less),f(den-less),f(P)))
