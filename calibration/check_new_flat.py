"""New versus old master flat: agreement of the five sets, ratio map, and flatness of real sky (NGC 1360 frames, few nebulae)."""
import sys,glob,numpy as np; sys.path.insert(0,'../quasar_photo'); from xisf_reader import read_xisf; from astropy.io import fits; from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B='/Volumes/Jiamu12/asiair_data/'; t='_test' if 'test' in sys.argv else ''; S=np.load('sets%s.npy'%t); S=S/np.median(S,(1,2),keepdims=True); m=S.mean(0); y,x=np.mgrid[:130,:195]; A=np.stack([np.ones(x.size),x.ravel()/195-.5,y.ravel()/130-.5],1)
for i,s in enumerate(S): r=(s/m-1).ravel()*100; c=np.linalg.lstsq(A,r,rcond=None)[0]; print('set %d against the mean: left-right tilt %+.2f%%, top-bottom %+.2f%%, remaining %.3f%%'%(i+1,c[1],c[2],(r-A@c).std()))
new=fits.getdata('masterflat_rgb_dec12_26%s.fits'%t); bias=read_xisf(B+'Calibration_data/Bias/Masterbias_gain100.xisf')[0][0]*65535; old=(read_xisf(B+'Calibration_data/Flat/masterflat_rgb_dec17_25.xisf')[0][0]*65535-bias).astype('f4')
for i in (0,1):
    for j in (0,1): old[i::2,j::2]/=np.median(old[i::2,j::2]); new[i::2,j::2]/=np.median(new[i::2,j::2])
b4=lambda a,n=16:a[:a.shape[0]//n*n,:a.shape[1]//n*n].reshape(a.shape[0]//n,n,-1,n)
R=b4(new/old).mean((1,3)); print('new/old: 5-95%% range %.2f%% to %.2f%%'%tuple(100*(np.percentile(R,[5,95])-1))); D=R/gaussian_filter(R,12)-1; print('small-scale difference (dust shadows): rms %.3f%%, extremes %.2f%% %.2f%%'%(100*D.std(),100*D.min(),100*D.max()))
dark=read_xisf(B+'Calibration_data/Dark/masterdark_120s_nov28_25.xisf')[0][0]*65535; F=sorted(glob.glob(B+'Dec_12_2026/Plan/Light/NGC 1360/Light*.fit'))[::4]; st=[]
L=np.stack([fits.getdata(f).astype('f4')-dark for f in F]); L/=np.median(L,(1,2),keepdims=True); L=np.median(L,0)
G=[]
for nm,f in (('old flat',old),('new flat',new)):
    c=(L/f)[0::2,1::2]; v=np.median(b4(c,16).transpose(0,2,1,3).reshape(130,195,-1),2); v/=np.median(v); r=v.ravel(); P=np.stack([np.ones(r.size),x.ravel()/195-.5,y.ravel()/130-.5],1); k=np.ones(r.size,bool)
    for _ in range(6): q=np.linalg.lstsq(P[k],r[k],rcond=None)[0]; e=r-P@q; s=1.4826*np.median(abs(e[k])); k=abs(e)<4*s
    e=e.reshape(130,195); h=gaussian_filter(e,1)-gaussian_filter(e,8); z=gaussian_filter(np.where(k.reshape(e.shape),e,0),6); cr=np.r_[z[:12,:12].mean(),z[:12,-12:].mean(),z[-12:,:12].mean(),z[-12:,-12:].mean()]; print('%s: tilt %.2f%% %.2f%% | curved residual rms %.3f%% | corners %s %% | small-scale rms %.3f%%'%(nm,100*q[1],100*q[2],100*z.std(),(100*cr).round(2),100*1.4826*np.median(abs(h)))); G.append(e)
f,a=plt.subplots(1,3,figsize=(27,6))
for p,(n_,v,l) in zip(a,[('new flat / old flat',R-1,.03),('sky after old flat, tilt removed',G[0],.015),('sky after new flat, tilt removed',G[1],.015)]): i=p.imshow(v*100,cmap='gray',vmin=-l*100,vmax=l*100); p.set_title(n_+' [percent]',fontsize=18); p.axis('off'); plt.colorbar(i,ax=p)
plt.tight_layout(); plt.savefig('plots/check_new_flat.png',dpi=70)
