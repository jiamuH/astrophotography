"""Where do the vertical stripes come from? Compare the narrow column pattern of the stack with raw frames, bias, dark and flat (green pixels, rows below the Orion Nebula)."""
import sys,glob,numpy as np; sys.path[:0]=['../quasar_photo','../neptune_stack','../ngc1360']
from astropy.io import fits; from scipy.ndimage import gaussian_filter; from xisf_reader import read_xisf; from stack_ngc1360 import B
hp=lambda c,s=30:c-gaussian_filter(c,s,mode='nearest')
def cols(d,r=(1000,4100)):   # mean of clipped green values per pair of columns
    g=np.stack([(d[r[0]:r[1]:2,1::2]),(d[r[0]+1:r[1]:2,0::2])]).astype('f8'); m=np.median(g); s=1.4826*np.median(abs(g-m)); g=np.where(abs(g-m)<3*s,g,np.nan); return np.nanmean(g,(0,1))
F=sorted(glob.glob(B+'Dec_12_2026/Plan/Light/NGC 1999/Light*.fit'))[:446]; R=lambda p:read_xisf(B+'Calibration_data/'+p)[0][0]*65535
raw=[cols(fits.getdata(f)) for f in F[::37]]; a,b=np.mean(raw[::2],0),np.mean(raw[1::2],0); allr=np.mean(raw,0); sky=np.median(allr)-500
P={'raw frames':allr,'bias (gain 100)':cols(R('Bias/Masterbias_gain100.xisf')),'dark 120 s (gain 100)':cols(R('Dark/masterdark_120s_nov28_25.xisf'))}
fl=cols(R('Flat/masterflat_rgb_dec17_25.xisf')); P['flat, scaled to the sky']=fl/np.median(fl)*sky
L=fits.getdata('rcastro/0_linear.fits')[1].astype('f8')*120000-200; g=L[900:]; m=np.median(g); s=1.4826*np.median(abs(g-m)); c=np.nanmean(np.where(abs(g-m)<3*s,g,np.nan),0); c=c[:c.size//2*2].reshape(-1,2).mean(1)
n=c.size; sm=lambda v:gaussian_filter(hp(v),2)[60:-60]
print('stack stripes: rms %.3f counts, peak to peak %.3f; sky %.1f counts, noise per pixel after stacking ~0.2'%(sm(c).std(),np.ptp(sm(c)),sky))
print('raw pattern repeatability, half of frames against other half: correlation %.2f'%np.corrcoef(sm(a),sm(b))[0,1])
for k,v in P.items():
    best=max((np.corrcoef(sm(c),sm(v[o:o+n]))[0,1],o) for o in range(0,v.size-n+1)); print('%-26s rms %.3f counts  correlation with stack stripes %.2f (column offset %d, expected ~20)'%(k,sm(v).std(),*best))
f=np.abs(np.fft.rfft(hp(c)))**2; q=np.fft.rfftfreq(n); i=np.argsort(-f)[:5]; print('strongest spacings [camera pixels]',np.round(2/q[i],0))
