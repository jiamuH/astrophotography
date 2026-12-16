"""Twilight flats of 12 Dec 2026 -> calibration/masterflat_rgb_dec12_26.fits (bias subtracted, each colour normalised to 1).
Each exposure-time set is combined on its own, so the sets can be compared as independent checks. Option --test: 4 frames per set."""
import sys,glob,re,time,argparse,collections,numpy as np; from concurrent.futures import ThreadPoolExecutor; from astropy.io import fits
sys.path.insert(0,'quasar_photo'); from xisf_reader import read_xisf; B='/Volumes/Jiamu12/asiair_data/'
ap=argparse.ArgumentParser(); ap.add_argument('--test',action='store_true'); o=ap.parse_args(); t0=time.time()
F=sorted(glob.glob(B+'Dec_13_2026/Autorun/Flat/Flat_*20261212*.fit')); G=collections.defaultdict(list)
for f in F: G[re.search(r'Flat_([\d.]+m?s)',f)[1]].append(f)
bias=(read_xisf(B+'Calibration_data/Bias/Masterbias_gain100.xisf')[0][0]*65535).astype('f4'); print('bias level %.1f'%np.median(bias))
def norm(a):
    lv=[]
    for i in (0,1):
        for j in (0,1): m=float(np.median(a[i::2,j::2][600:1500:3,1000:2100:3])); a[i::2,j::2]/=m; lv.append(m)
    return a,lv
S=[]; N=[]
with ThreadPoolExecutor(4) as ex:
    for k,v in sorted(G.items()):
        v=v[::5] if o.test else v; R=list(ex.map(lambda f:norm(fits.getdata(f).astype('f4')-bias),v)); q=np.stack([r[0] for r in R]); lv=np.array([r[1] for r in R]); out=np.empty(q.shape[1:],'f4')
        def comb(y): c=q[:,y:y+200]; md=np.median(c,0); ok=abs(c-md)<.05; out[y:y+200]=(c*ok).sum(0)/np.maximum(ok.sum(0),1)
        list(ex.map(comb,range(0,q.shape[1],200))); S.append(out); N.append(len(v)); print('%-8s %2d frames, levels above bias (4 colour pixels) first %s last %s  [%.0f s]'%(k,len(v),lv[0].round(),lv[-1].round(),time.time()-t0),flush=True)
M=np.average(S,axis=0,weights=N).astype('f4'); M,_=norm(M); h=fits.Header({'NCOMBINE':sum(N),'DATE-OBS':'2026-12-13','COMMENT':'bias subtracted, normalised'}); n='calibration/masterflat_rgb_dec12_26%s.fits'%('_test' if o.test else ''); fits.writeto(n,M,h,overwrite=True); np.save('calibration/sets%s.npy'%('_test' if o.test else ''),np.stack([s[:4160,:6240].reshape(130,32,195,32).mean((1,3)) for s in S])); print('saved',n,'%.0f s'%(time.time()-t0))
