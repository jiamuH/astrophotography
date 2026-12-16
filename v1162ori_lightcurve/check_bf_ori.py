"""Independent check of the BF Ori brightening: simple aperture photometry in the two stacked images (night 2 was scaled to night 1), against stars nearby."""
import numpy as np; from astropy.io import fits; from astropy.wcs import WCS; from photometry import catalogue
ids,cat=catalogue(); P='../ngc1999/'; A,B=[fits.getdata(P+f) for f in ('ngc1999_newflat.fits','ngc1999_night2.fits')]; w=WCS(fits.getheader(P+'ngc1999_newflat.fits'),naxis=2)
x,y=w.all_world2pix(cat[:,0],cat[:,1],0); x=x+5; bf=[l.split('\t') for l in open('vsx.tsv') if l.startswith('BF Ori')][0]; j=np.argmin(np.hypot(cat[:,0]-float(bf[1]),cat[:,1]-float(bf[2])))
def ap(I,u,v):
    i,k=int(round(v)),int(round(u)); q=I[1][i-8:i+9,k-8:k+9]; a,b=np.unravel_index(np.nanargmax(q),q.shape); i+=a-8; k+=b-8; Y,X=np.mgrid[-25:26,-25:26]; r=np.hypot(X,Y); return [np.nansum(s[r<9])-np.nanmedian(s[(r>16)&(r<24)])*(r<9).sum() for s in I[:,i-25:i+26,k-25:k+26]]
near=[i for i in np.argsort(np.hypot(x-x[j],y-y[j])) if 9.6<cat[i,2]<11.8 and 60<x[i]<6180 and 60<y[i]<4110 and i!=j][:25]; D=lambda i:-2.5*np.log10(np.array(ap(B,x[i],y[i]))/np.array(ap(A,x[i],y[i])))
o=np.array([D(i) for i in near]); m=np.median(o,0); s=1.4826*np.median(abs(o-m),0); print('25 nearby stars, night 2 minus night 1: red %+.3f green %+.3f blue %+.3f, scatter %.3f %.3f %.3f'%(*m,*s)); print('BF Ori relative to them:                red %+.3f green %+.3f blue %+.3f mag'%tuple(D(j)-m))
