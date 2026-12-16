"""Colour of the faint extended light in the plain stack (white = Sun-like star), before and after the colour handling of the final picture."""
import numpy as np; from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import maximum_filter,gaussian_filter
R=lambda n:fits.getdata('rcastro/%s.fits'%n).astype('f4')*120000-200
wb=np.load('rcastro/white.npy'); raw=R('0_linear')*wb; star=maximum_filter((R('2_denoised')-R('3_starless')).mean(0)>.5,11); n=16; H,W=raw.shape[1]//n,raw.shape[2]//n
b=np.stack([np.nanmedian(np.where(star,np.nan,c)[:H*n,:W*n].reshape(H,n,W,n).transpose(0,2,1,3).reshape(H,W,-1),2) for c in raw]); b=np.where(np.isfinite(b),b,np.nanmedian(b,(1,2),keepdims=True))
np.save('rcastro/blocks.npy',b); pm=2.07*n/60
print('level of the faint light (R,G,B counts) by region, after white balance')
px=lambda x,y:(int(y*2.612/n),int(x*2.612/n))
for name,(x,y) in {'left bottom':(300,1350),'left middle':(150,800),'above NGC 1999':(1190,690),'brown arc':(1150,745),'south of iota Ori':(1250,450),'near 49 Ori':(860,1100),'right dark':(2100,700),'right bottom':(2200,1450),'Orion outer glow left':(960,80),'Orion red':(1200,60)}.items():
    i,j=px(x,y); v=b[:,i-4:i+5,j-4:j+5].mean((1,2)); print('%-24s'%name,v.round(2))
hp=lambda a,lo,hi:gaussian_filter(a,lo/pm/2.355)-gaussian_filter(a,hi/pm/2.355)
D=np.stack([hp(c,4,30) for c in b]); y,x=np.mgrid[:H,:W]
for name,k in {'around NGC 1999':(abs(x*n-3100)<700)&(abs(y*n-1800)<600),'left side':(x*n<2300)&(y*n>900),'right side':(x*n>4000)&(y*n>900)}.items():
    g=D[:,k]; m=g.mean(0); print('%-18s structure per unit brightness R %.2f G %.2f B %.2f ; rms %s'%(name,*(g@m/(m@m)),g.std(1).round(3)))
