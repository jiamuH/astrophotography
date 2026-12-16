"""Old-flat stack against new-flat stack: where do they differ, and which agrees better with the independent duo-band hydrogen-alpha and survey?"""
import warnings; warnings.filterwarnings('ignore')
import numpy as np; from astropy.io import fits; from scipy.ndimage import gaussian_filter,median_filter
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
m=40; L=lambda f:fits.getdata(f)[:,m:-m,m:-m].astype('f4'); o,w=L('ngc1999_stack.fits'),L('ngc1999_newflat.fits'); n=16; H,W=o.shape[1]//n,o.shape[2]//n
b=lambda a:np.nanmedian(a[:H*n,:W*n].reshape(H,n,W,n).transpose(0,2,1,3).reshape(H,W,-1),2); O,N=[np.stack([b(c) for c in s]) for s in (o,w)]; y,x=np.mgrid[:H,:W]; low=y*n>900
for s,nm in ((o,'old'),(w,'new')): d=s[1][1000:3800:3]; print(nm,'flat: pixel noise %.3f, column stripes rms %.4f'%(1.4826*np.nanmedian(abs(np.diff(d,axis=1)))/2**.5,(lambda c:1.4826*np.median(abs(c-median_filter(c,31))))(np.nanmedian(s[1][900:],0))))
D=N-O; D-=np.median(D,(1,2),keepdims=True); P=np.stack([np.ones(x.size),x.ravel()/W-.5,y.ravel()/H-.5],1)
for i,c in enumerate('RGB'): q=np.linalg.lstsq(P[low.ravel()],D[i][low],rcond=None)[0]; r=(D[i].ravel()-P@q).reshape(H,W); h=gaussian_filter(r,1.5)-gaussian_filter(r,12); print(c,'new minus old: tilt %.3f %.3f counts; remaining smooth %.3f; patches rms %.4f max %.3f'%(q[1],q[2],gaussian_filter(r,12)[low].std(),h[low].std(),abs(h[low]).max()))
z=np.load('rcastro/duo_blocks.npz'); u,cov=z['b'],z['cov']; k=cov&(y*n>1500); pm=2.07*n/60; bp=lambda a:gaussian_filter(median_filter(a,5),8/pm/2.355)-gaussian_filter(median_filter(a,5),40/pm/2.355)
for nm,s in (('old',O),('new',N)): print(nm,'match with duo-band: red %.3f, red minus green %.3f, green with duo green %.3f'%(np.corrcoef(bp(s[0])[k],bp(u[0])[k])[0,1],np.corrcoef(bp(s[0]-s[1])[k],bp(u[0])[k])[0,1],np.corrcoef(bp(s[1])[k],bp(u[1])[k])[0,1]),'| left-right colour drift red-green %.2f counts'%(np.median((s[0]-s[1])[60:,-40:-5])-np.median((s[0]-s[1])[60:,5:40])))
f,a=plt.subplots(1,3,figsize=(27,6))
for p,(t,v,l) in zip(a,[('old flat, green',O[1]-np.median(O[1]),.5),('new flat, green',N[1]-np.median(N[1]),.5),('new minus old',D[1],.1)]): i=p.imshow(v,cmap='gray',vmin=-l,vmax=l); p.set_title(t+' [counts]',fontsize=18); p.axis('off'); plt.colorbar(i,ax=p)
plt.tight_layout(); plt.savefig('plots/compare_flats.png',dpi=70)
