"""Does an old master flat still match? Compare the median of the frames (superpixel, bias/dark subtracted) with and without each flat."""
import sys,glob,numpy as np; sys.path.insert(0,'../quasar_photo')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits; from xisf_reader import read_xisf; from scipy.ndimage import median_filter
B='/Volumes/Jiamu12/asiair_data/'; F=sorted(glob.glob(B+'Dec_12_2026/Plan/Light/NGC 1360/Light*.fit'))
sp=lambda d:np.stack([d[::2,::2],(d[::2,1::2]+d[1::2,::2])/2,d[1::2,1::2]])
rb=lambda a,n=16:np.median(a[:,:a.shape[1]//n*n,:a.shape[2]//n*n].reshape(3,a.shape[1]//n,n,-1,n).transpose(0,1,3,2,4).reshape(3,a.shape[1]//n,-1,n*n),-1)
R=lambda p:read_xisf(B+'Calibration_data/'+p)[0][0]*65535
dark=R('Dark/masterdark_120s_nov28_25.xisf'); bias=R('Bias/Masterbias_gain100.xisf')
L=np.median([rb(sp(fits.getdata(f).astype('f4')-dark)) for f in F[::5]],0); H,W=L.shape[1:]
y,x=np.mgrid[-1:1:H*1j,-1:1:W*1j]
def poly(a,deg):
    A=np.stack([x**i*y**j for i in range(deg+1) for j in range(deg+1-i)],-1).reshape(-1,(deg+1)*(deg+2)//2); v=a.ravel(); k=np.ones(v.size,bool)
    for _ in range(8):
        c=np.linalg.lstsq(A[k],v[k],rcond=None)[0]; r=v-A@c; s=1.4826*np.median(abs(r[k])); k=(r<2*s)&(r>-4*s)
    return (A@c).reshape(a.shape),s
res={'none':L}
for n in ('masterflat_rgb_dec17_25','masterflat_rgb_nov28','masterflat_rgb','cloudbased_masterflat','masterflat_rgb_clonestamp'):
    f=rb(sp(R('Flat/%s.xisf'%n)-bias)); res[n]=L/(f/np.median(f,axis=(1,2),keepdims=True))
fig,ax=plt.subplots(len(res),2,figsize=(12,4*len(res)))
for i,(n,a) in enumerate(res.items()):
    g=a[1]/np.median(a[1]); c=[np.median(g[s]) for s in (np.s_[:15,:15],np.s_[:15,-15:],np.s_[-15:,:15],np.s_[-15:,-15:])]
    print('%-28s corners/centre(green) %s  scatter left after polynomial degree 1: %.2f%%  2: %.2f%%  4: %.2f%%'%(n,np.round(np.array(c)/np.median(g[H//2-10:H//2+10,W//2-10:W//2+10]),3),*[100*poly(g,q)[1] for q in(1,2,4)]))
    ax[i,0].imshow(g,vmin=.85,vmax=1.1,cmap='gray'); ax[i,0].set_title(n); ax[i,1].imshow(median_filter(g/poly(g,2)[0],5),vmin=.985,vmax=1.02,cmap='gray')
plt.tight_layout(); plt.savefig('plots/check_flat.png',dpi=70)
