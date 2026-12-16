"""Do the faint wisps in the starless picture follow infrared dust? -> plots/wisps_vs_dust.png and correlation numbers"""
import sys,io,contextlib,numpy as np
with contextlib.redirect_stdout(io.StringIO()): import plot_galaxies as g
from astropy.io import fits; from scipy.ndimage import gaussian_filter,shift; plt=g.plt
yy,xx=np.where(g.cov); Y0,Y1,X0,X1=yy.min()*2,yy.max()*2,xx.min()*2,xx.max()*2; cov=np.repeat(np.repeat(g.cov,2,0),2,1)
s=fits.getdata('rcastro/3_starless.fits').mean(0)*100000; F=np.zeros((5200,6900),'f4'); F[Y0:Y1,X0:X1]=s; C=cov[:5200,:6900]*1.; b=lambda q:np.median(q[:5200,:6900].reshape(520,10,690,10).transpose(0,2,1,3).reshape(520,690,100),2)
S=b(F); M=b(C)>.5; from scipy.ndimage import binary_erosion; E=binary_erosion(M,iterations=12)
def band(q,a,z):
    q=np.where(M&np.isfinite(q),q,0); f=lambda s:gaussian_filter(q,s)/np.maximum(gaussian_filter(M*1.,s),.05); return f(a)-f(z)
m=[('Your~starless~stack',S)]+[(n,np.squeeze(fits.getdata('surveys/'+f)).astype('f8')) for n,f in (('WISE~12~micron','wise12.fits'),('AKARI~140~micron','akari140.fits'))]
B=[band(np.clip(q,*np.nanpercentile(q[E],[.3,99.5])),3,50) for _,q in m]
for i in (1,2):
    r=np.corrcoef(B[0][E],B[i][E])[0,1]; n=[]
    for dy in range(-150,151,50):
        for dx in range(-200,201,50):
            if abs(dy)+abs(dx)>=100:
                q=shift(B[i],(dy,dx),order=0,cval=np.nan); k=E&np.isfinite(q)&shift(E*1.,(dy,dx),order=0).astype(bool); n.append(np.corrcoef(B[0][k],q[k])[0,1])
    print(m[i][0],'correlation %.2f; after shifting the map by 0.6 deg or more: mean %.2f, scatter %.2f, largest %.2f'%(r,np.mean(n),np.std(n),max(n)))
fig,a=plt.subplots(1,3,figsize=(21,5.4))
for x,(n,_),q in zip(a,m,B): l=np.percentile(q[E],[2,99]); x.imshow(np.where(M,q,np.nan),origin='lower',cmap='gray',vmin=l[0],vmax=l[1]); x.set_xticks([]); x.set_yticks([]); x.text(.03,.04,r'$\rm %s$'%n,transform=x.transAxes,bbox=dict(fc='w',ec='none'))
plt.subplots_adjust(.003,.005,.997,.995,.01); fig.savefig('plots/wisps_vs_dust.png',dpi=100); print('starless sky percentiles',np.percentile(S[E],[1,10,50,90,99]).round(1))
