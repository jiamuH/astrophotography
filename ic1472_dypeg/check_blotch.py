"""What are the dark blotches in the stack? Lists dark areas in the test stack, and their place and level on the sensor, in flat, dark and raw frames."""
import numpy as np,warnings; warnings.filterwarnings('ignore'); import stack_field as sf
from astropy.io import fits; from scipy.ndimage import median_filter,label,find_objects
from photometry import calibration
h=fits.open('stack_field_test.fits'); im=h[0].data; wt=h[1].data; K=20; g=np.stack([np.nanmedian(q[:5200//K*K,:6900//K*K].reshape(260,K,345,K).transpose(0,2,1,3).reshape(260,345,-1),2) for q in im]); m=g[1]-median_filter(np.nan_to_num(g[1]),25); s=1.4826*np.nanmedian(abs(m)); W=wt[1][::K,::K][:260,:345]
L,n=label((m<-5*s)&(W>3)); dark,flat,_=calibration(2); C,_,_=sf.solve(80); p=sf.pos[80]*2+.5; print('ripple %.2f'%s)
for i,o in sorted(enumerate(find_objects(L)),key=lambda v:-(L[v[1]]==v[0]+1).sum())[:8]:
    yy,xx=np.where(L==i+1); Y,X=yy.mean()*K+K/2,xx.mean()*K+K/2; ok=np.isfinite(p).all(1); j=np.argsort(np.hypot(*(sf.XY[ok]-[X,Y]).T))[:8]; A=np.column_stack([np.ones(8),sf.XY[ok][j]]); u,v=[float(np.array([1,X,Y])@np.linalg.lstsq(A,p[ok][j,k],rcond=None)[0]) for k in (0,1)]
    d=fits.getdata(sf.z['files'][80]).astype('f4'); f=lambda q,r=20:[round(float(np.median(q[int(v)-r+b:int(v)+r+b,int(u)-r+a:int(u)+r+a])),3) for a,b in ((0,0),(150,0),(-150,0),(0,150))]
    if 200<u<6000 and 200<v<3900: print('blocks %d at output %.0f,%.0f sensor %.0f,%.0f level R,G,B'%(len(yy),X,Y,u,v),np.round(g[:,yy,xx].mean(1),1),'| centre and 3 neighbours: flat',f(flat),'raw',f(d),'dark',f(dark))
