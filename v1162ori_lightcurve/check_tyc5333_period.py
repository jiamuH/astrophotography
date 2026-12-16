"""Does the TESS period of TYC 5333-24-1 describe our two nights? Sine fits to both nights on the shared brightness scale."""
import numpy as np
a,b=[np.load('field_variables_night%d.npz'%i) for i in (1,2)]; F=[np.load('fader_night%d.npz'%n) for n in (1,2)]; j=np.where(a['ids']==3016449200924716032)[0][0]; D0=(F[1]['bjd0']-F[0]['bjd0'])*24
d=b['med']-a['med']; A=np.column_stack([np.ones(len(d)),a['col']-.8,a['pos']-a['pos'].mean(0)]); g=a['use']&b['use']&np.isfinite(d)
for _ in range(6): c=np.linalg.lstsq(A[g],d[g],rcond=None)[0]; r=d-A@c; g=a['use']&b['use']&np.isfinite(d)&(abs(r)<3*1.4826*np.median(abs(r[g])))
T=[];Y=[]
for n,(f,nb) in enumerate(zip(F,(10,4))): y=f['y'][:,0]-(A@c)[j]*n; m=np.nanmedian(y); y=np.where(abs(y-m)<.06,y,np.nan); K=len(y)//nb; T+=list(f['t'][:K*nb].reshape(K,nb).mean(1)+D0*n); Y+=list(np.nanmean(y[:K*nb].reshape(K,nb),1))
T,Y=np.array(T),np.array(Y); print('%d averages, scatter about constant %.4f mag'%(len(T),Y.std()))
def fit(P): B=np.column_stack([np.ones(len(T)),np.sin(2*np.pi*T/24/P),np.cos(2*np.pi*T/24/P)]); q=np.linalg.lstsq(B,Y,rcond=None)[0]; return (Y-B@q).std(),2*np.hypot(*q[1:]),np.linalg.cond(B)
for P in (.597,1.194): print('period %.3f d: scatter %.4f mag, full range %.3f mag, condition %.0f'%(P,*fit(P)))
G=np.linspace(.3,3,2000); s=np.array([fit(P)[:2] for P in G]); k=np.argsort(s[:,0]); print('share of other periods 0.3-3 d that fit as well as 0.597 (within 10%%): %.2f'%(s[:,0]<1.1*fit(.597)[0]).mean(),' best',G[k[0]].round(3),s[k[0]].round(4))
