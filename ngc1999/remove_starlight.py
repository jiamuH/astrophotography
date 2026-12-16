"""Subtract reflected starlight that passes the duo-band filter: its ratio to the broadband red channel is measured on stars -> rcastro/halpha_clean.fits"""
import numpy as np; from astropy.io import fits; from scipy.ndimage import gaussian_filter
g=lambda n,F,z:fits.getdata('rcastro/%s.fits'%n)[0].astype('f4')*F-z
sd=g('duo_dn',65535,200)-g('duo_sl',65535,200); d3=g('3_starless',120000,200); sb=g('2_denoised',120000,200)-d3; h=fits.getdata('rcastro/halpha_rayleigh.fits'); n=24; H,W=2400//n,4680//n
f=lambda a:a[:H*n,:W*n].reshape(H,n,W,n).sum((1,3)); a,b=f(sd),f(sb); k=(b>300)&(b<20000)&(np.arange(H)[:,None]*n>700); r=np.median(a[k]/b[k]); print('filter passes %.2f duo-band counts per broadband count (%d star boxes, scatter %.2f)'%(r,k.sum(),1.4826*np.median(abs(a[k]/b[k]-r))))
# 0.0031 broadband counts per Rayleigh are hydrogen-alpha itself: solve both equations
S=.1089; e=.0031; c=gaussian_filter(d3,1.2); c=c-np.median(c[900:2400,:4690]); out=(h-c*r/S)/(1-e*r/S); y,x=2050,3098
for nm,s in (('NGC 1999',np.s_[y-12:y+13,x-12:x+13]),('HH 2',np.s_[2165:2180,3120:3135]),('typical',np.s_[900:2400,:4690])): print(nm,'Rayleigh before %.0f after %.0f'%(np.median(h[s]),np.median(out[s])))
fits.writeto('rcastro/halpha_clean.fits',out.astype('f4'),overwrite=True)
