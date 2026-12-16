"""Full stack against the 12-frame test: pixel noise, empty pixels, star shape, background evenness.Argument: stack path without .fits (default ic2423/ic2423_stack); its _test version is checked too. Run from the astrophotography folder."""
import sys
import numpy as np; from astropy.io import fits; from scipy.ndimage import maximum_filter
P=sys.argv[1] if len(sys.argv)>1 else 'ic2423/ic2423_stack'
for n in (P+'_test',P):
    d=fits.getdata('%s.fits'%n).astype('f4'); g=d[1]; c=g[300:-300,300:-300]; s=[1.4826*np.nanmedian(abs(np.diff(q[300:-300:3,300:-300:3],axis=1)))/2**.5 for q in d]; b=np.array([np.nanmedian(c[i:i+350,j:j+350]) for i in range(0,3500,350) for j in range(0,5600,350)])
    m=np.where((g==maximum_filter(np.nan_to_num(g),15))&(g-np.nanmedian(g)>2000)&(g-np.nanmedian(g)<15000)); W=[]
    for y,x in zip(*m):
        if 20<y<g.shape[0]-20 and 20<x<g.shape[1]-20:
            t=g[y-8:y+9,x-8:x+9]
            if np.isnan(t).any(): continue
            t=(t-np.median(t)); Y,X=np.mgrid[-8:9,-8:9]; k=t>.1*t.max(); w=t*k; w/=w.sum(); my,mx=(w*Y).sum(),(w*X).sum(); C=np.array([[(w*(X-mx)**2).sum(),(w*(X-mx)*(Y-my)).sum()],[0,(w*(Y-my)**2).sum()]]); C[1,0]=C[0,1]; e=np.sqrt(np.linalg.eigvalsh(C)); W.append((2.355*e.mean(),e[0]/e[1]))
    W=np.array(W); print(n,fits.getheader('%s.fits'%n)['NCOMBINE'],'noise R,G,B',np.round(s,2),'empty %.3f%%'%(100*np.isnan(g).mean()),'background blocks spread %.2f'%(1.4826*np.median(abs(b-np.median(b)))),'stars %d width %.2f px, axis ratio %.2f'%(len(W),*np.median(W,0)))
