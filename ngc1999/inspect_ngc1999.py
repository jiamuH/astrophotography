"""Zero level at gain 0, fit of the old flat, and drift of the frames."""
import sys,glob,numpy as np; sys.path[:0]=['../quasar_photo','../neptune_stack','../ngc1360']
from astropy.io import fits; from xisf_reader import read_xisf; from stack_ngc1360 import master,B; import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
F=sorted(glob.glob(B+'Dec_12_2026/Plan/Light/NGC 1999/Light*.fit')); print(len(F),F[0][-60:],F[445][-60:]); h=fits.getheader(F[200]); print({k:h.get(k) for k in('GAIN','OFFSET','EGAIN','EXPTIME','CCD-TEMP','ROTATOR','RA','DEC')})
d=np.median([fits.getdata(f).astype('f4') for f in F[:440:20]],0)
print('left columns',[round(float(np.median(d[:,i])),1) for i in (0,1,2,3,4,5,6,8,10,50)],'right',[round(float(np.median(d[:,-i])),1) for i in (1,2,3,4,5,6,8,9,10,50)]); print('top rows',[round(float(np.median(d[i])),1) for i in range(4)])
dark,flat,bad=master(B+'Calibration_data/Flat/masterflat_rgb_dec17_25.xisf')
rb=lambda a,n=16:np.median(a[:a.shape[0]//n*n,:a.shape[1]//n*n].reshape(a.shape[0]//n,n,-1,n).transpose(0,2,1,3).reshape(a.shape[0]//n,-1,n*n),-1)
g=(d[::2,1::2]+d[1::2,::2])/2; f=(flat[::2,1::2]+flat[1::2,::2])/2; G=rb(g); Q=rb(f); print('median RGB raw',[float(np.median(d[i::2,j::2])) for i,j in((0,0),(0,1),(1,1))])
# zero level from the vignetting itself: sky = zero + s*flat, darkest blocks only
fig,ax=plt.subplots(1,4,figsize=(24,5)); 
for a,z in zip(ax,(None,490,500,505)):
    q=G if z is None else (G-z)/Q; a.imshow(q/np.median(q),vmin=.9 if z else .99,vmax=1.2 if z else 1.02,cmap='gray'); a.set_title('raw' if z is None else 'zero %s'%z)
plt.tight_layout(); plt.savefig('plots/inspect.png',dpi=60)
