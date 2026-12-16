"""Strength of light/dark patches after each processing step, right-hand part of the field away from Orion; stars masked identically."""
import numpy as np; from astropy.io import fits; from scipy.ndimage import maximum_filter,gaussian_filter
y0,y1,x0,x1=1800,4000,3900,6100; I={n:fits.getdata('rcastro/%s.fits'%n)[:,y0:y1,x0:x1].mean(0).astype('f4')*120000-200 for n in ('0_linear','1_sharp','2_denoised','3_starless')}
star=maximum_filter((I['2_denoised']-I['3_starless'])>.5,11); m=(~star).astype('f4'); sm=lambda a,s:gaussian_filter(a*m,s)/np.maximum(gaussian_filter(m,s),.05)
names={'0_linear':'plain stack','1_sharp':'+ sharpening','2_denoised':'+ noise reduction','3_starless':'+ star removal'}; B={}
for n,d in I.items():
    px=1.4826*np.median(abs((d-sm(d,8))[~star])); r=[]
    for s in (4,10,25): v=sm(d,s)-sm(d,3*s); B[n,s]=v[~star][::50]; r.append(1.4826*np.median(abs(v[~star]-np.median(v[~star]))))
    print('%-18s pixel grain %.3f | patches ~%s px: %s | match with plain stack %s'%(names[n],px,'10/25/60',' '.join('%.3f'%q for q in r),' '.join('%.2f'%np.corrcoef(B[n,s],B['0_linear',s])[0,1] for s in (4,10,25))))
