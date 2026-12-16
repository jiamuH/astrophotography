"""Noise, empty pixels and background evenness of several stacks (same measures as ic2423/check_stack.py). Usage: python3 pipeline/compare_stacks.py A.fits B.fits ..."""
import sys,os,numpy as np; from astropy.io import fits
for p in sys.argv[1:]:
    d=fits.getdata(p).astype('f4'); g=d[1]; c=g[300:-300,300:-300]; s=[1.4826*np.nanmedian(abs(np.diff(q[300:-300:3,300:-300:3],axis=1)))/2**.5 for q in d]
    b=np.array([np.nanmedian(c[i:i+350,j:j+350]) for i in range(0,c.shape[0]-349,350) for j in range(0,c.shape[1]-349,350)])
    print('%-28s noise R,G,B %s  empty %.3f%%  background blocks spread %.2f'%(os.path.basename(p),np.round(s,2),100*np.isnan(g).mean(),1.4826*np.median(abs(b-np.median(b)))))
