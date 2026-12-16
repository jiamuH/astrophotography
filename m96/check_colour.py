"""Independent check of the borrowed colour balance: median red/green and blue/green of unsaturated field stars in the balanced linear images (rcastro/0_linear.fits) of M96 and IC 2423."""
import numpy as np; from astropy.io import fits; from scipy.ndimage import maximum_filter,uniform_filter
for n in ('../m96','../ic2423'):
    d=fits.getdata(n+'/rcastro/0_linear.fits').astype('f4')*1e5-300; g=d[1]; m=(g==maximum_filter(g,15))&(g>300)&(g<15000); r=[]
    box=lambda q,s:uniform_filter(q,s)*s*s
    for c in range(3): r.append(box(d[c],7)-49*(box(d[c],21)-box(d[c],7))/(441-49))   # 7x7 sum minus the surrounding ring's level
    y,x=np.where(m); k=(y>30)&(y<g.shape[0]-30)&(x>30)&(x<g.shape[1]-30); y,x=y[k],x[k]; F=np.array([q[y,x] for q in r]); ok=(F>0).all(0)
    print('%-9s %d stars: median red/green %.3f, blue/green %.3f'%(n[3:],ok.sum(),np.median(F[0,ok]/F[1,ok]),np.median(F[2,ok]/F[1,ok])))
