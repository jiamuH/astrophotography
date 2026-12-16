"""Temperature of V1162 Ori through the pulsation from the blue minus red colour -> plots/v1162ori_temperature.png
Colour to temperature slope from two routes: (1) Castelli and Kurucz model spectra through the camera response curves,
(2) comparison stars: camera colour against Gaia BP-RP, then the dwarf BP-RP to temperature relation of Mucciarelli et al. 2021.
The mean temperature is fixed to the published 7540 K (Hintz et al. 1998); only the change is measured."""
import sys; sys.argv=['x']
import json; from astropy.io import fits
from lightcurve import *
print('--- temperature'); T0=7540.
d=np.genfromtxt('v1162ori_lightcurve_rgb.csv',delimiter=',',names=True); Y={c:d[c+'_relative_mag'] for c in ('blue','green','red')}
# route 1: models
resp={c['channel'][0]:np.array([c['wavelength']['value'],c['values']['value']],float) for c in json.load(open('../quasar_photo/sony_imx571_response.json'))}
TT=np.array([7000,7250,7500,7750,8000.]); syn={}
for grav in ('g35','g40','g45'):
    m_={c:[] for c in 'BGR'}
    for t_ in TT:
        h=fits.getdata('models/ckp00_%d.fits'%t_); w=h['WAVELENGTH'].astype(float); f=h[grav].astype(float)
        for c in 'BGR':
            x,r=resp[c]; x=x*(10 if x.max()<2000 else 1); g=np.arange(3800,7000,1.); m_[c].append(-2.5*np.log10(np.sum(np.interp(g,w,f)*g*np.interp(g,x,r,left=0,right=0))))
    syn[grav]={c:np.array(v) for c,v in m_.items()}
def slope(v): return np.polyval(np.polyder(np.polyfit(TT-T0,v,2)),0)          # mag per K at T0
K={c:slope(syn['g40'][c]) for c in 'BGR'}; k1=1/(K['B']-K['R']); print('models: %.0f K per mag of blue-red (log g 3.5: %.0f, 4.5: %.0f)'%(k1,*[1/(slope(syn[g]['B'])-slope(syn[g]['R'])) for g in ('g35','g45')]))
# route 2: comparison stars
cam=np.nanmedian(E[2][0][ok],0)-np.nanmedian(E[0][0][ok],0); u_=E[1][1]&np.isfinite(cam)&(col<.95); keep=u_.copy()
for _ in range(8): q=np.polyfit(col[keep],cam[keep],1); r=cam-np.polyval(q,col); keep=u_&(abs(r)<3*1.4826*np.median(abs(r[keep])))
th=lambda c:.4929+.5092*c-.0353*c*c; c0=col[k]-.037; dT=(5040/th(c0+.02)-5040/th(c0-.02))/.04; k2=dT/q[0]
print('comparison stars: camera colour changes %.3f per mag of BP-RP (%d stars, scatter %.3f); V1162 Ori offset %.3f; mean temperature from BP-RP %.0f K; %.0f K per mag of blue-red'%(q[0],keep.sum(),r[keep].std(),r[k],5040/th(c0),k2))
kk=(k1+k2)/2
# curves
P0=1.8885; D=lambda x:np.column_stack([np.ones(len(x)),np.sin(2*np.pi*x/P0),np.cos(2*np.pi*x/P0),np.sin(4*np.pi*x/P0),np.cos(4*np.pi*x/P0)]); A=D(T); G_=D(grid); pinv=np.linalg.pinv(A)
def summary(Z):
    out=[]; cr=(grid>.9)&(grid<1.9)
    for a,b,ka in (('blue','red',kk),('blue','green',kk*(K['B']-K['R'])/(K['B']-K['G'])),('green','red',kk*(K['B']-K['R'])/(K['G']-K['R']))):
        v=G_@(pinv@((Z[a]-Z[b])*ka)); out+=[np.ptp(v),grid[cr][np.argmax(v[cr])]]
    gm=G_@(pinv@Z['green']); out.append(grid[cr][np.argmin(gm[cr])])
    s=pinv@((Z['blue']-Z['red'])*kk); rest=G_@(pinv@(Z['green']))-K['G']*(1/k1)*k1*(G_@s); out+=[np.ptp(K['G']*(G_@s)),np.ptp(rest)]
    return np.array(out)
M={c:A@(pinv@v) for c,v in Y.items()}; Rr={c:Y[c]-M[c] for c in Y}; rng=np.random.default_rng(5); B=15; n=len(T); S=[]
for _ in range(1000):
    j=np.concatenate([np.arange(a,a+B) for a in rng.integers(0,n-B,n//B+1)])[:n]; S.append(summary({c:M[c]+Rr[c][j] for c in Y}))
v=summary(Y); e=np.std(S,0)
for i,nm in enumerate(('blue-red','blue-green','green-red')): print('%-10s full range %.0f +/- %.0f K, hottest at %.2f +/- %.2f h'%(nm,v[2*i],e[2*i],v[2*i+1],e[2*i+1]))
print('maximum green light at %.2f h; hottest minus brightest %.1f +/- %.1f min'%(v[6],(v[1]-v[6])*60,np.std([s[1]-s[6] for s in S])*60)); print('green range from temperature alone %.3f +/- %.3f mag (observed 0.151); remainder %.3f +/- %.3f mag'%(v[7],e[7],v[8],e[8]))
print('slope uncertainty between routes: %.0f%%'%(100*abs(k1-k2)/kk/2))
tem=T0+(Y['blue']-Y['red']-(pinv@(Y['blue']-Y['red']))[0])*kk; m_=n//10; tb=T[:m_*10].reshape(m_,-1).mean(1); a_=tem[:m_*10].reshape(m_,-1)
fit=G_@(pinv@tem); band=np.std([G_@(pinv@((M['blue']+Rr['blue'][j]-M['red']-Rr['red'][j])*kk)) for j in [np.concatenate([np.arange(a,a+B) for a in rng.integers(0,n-B,n//B+1)])[:n] for _ in range(300)]],0)
fig,ax=plt.subplots(figsize=(11,7)); ax.axhspan(7430,7760,color='C0',alpha=.15,lw=0,label=r'$\rm Hintz~et~al.~1998$')   # light minimum to light maximum
for v_ in (7430,7760): ax.axhline(v_,color='C0',lw=1.5,ls=':')
ax.fill_between(grid,fit-band,fit+band,color='0.8',label=r'$\rm Fit~uncertainty$'); ax.plot(grid,fit,'k-',lw=2,label=r'$\rm Periodic~fit$')
ax.errorbar(tb,a_.mean(1),yerr=a_.std(1,ddof=1)/10**.5,fmt='o',color='C3',ms=8,capsize=4,elinewidth=2,label=r'$\rm This~work~(B-R)$')
# published single averages, drawn right of the data because they have no pulsation phase
for x_,(t_,e_,mk,cl,lb) in zip((3.12,3.2,3.28,3.36),((7540,None,'D','C0',None),(7515,158.5,'s','C1','LAMOST'),(7450,[[35],[42]],'^','C4','Gaia~DR3'),(7175,175,'v','C5','Solano~\&~Fernley~1997'))):
    ax.errorbar(x_,t_,yerr=e_,fmt=mk,color=cl,mec='k',ms=11,capsize=5,elinewidth=2,label=r'$\rm %s$'%lb if lb else None)
ax.axvline(3.05,color='0.5',lw=1); ax.set_xlim(-.1,3.45)
ax.axvline(v[6],color='C2',ls='--',lw=2,label=r'$\rm Maximum~light$'); ax.set_xlabel(r'$\rm Time~since~first~frame~[hours]$'); ax.set_ylabel(r'$T_{\rm eff}~\rm [K]$'); ax.minorticks_on(); ax.tick_params(which='both',direction='in',top=True,right=True); ax.tick_params(which='major',length=10,width=1.5); ax.tick_params(which='minor',length=5,width=1)
lo,hi=ax.get_ylim(); ax.set_ylim(6950,8130); ax.legend(fontsize=14,loc='upper center',ncol=2,columnspacing=1); plt.tight_layout(); plt.savefig('plots/v1162ori_temperature.png',dpi=200)
np.savetxt('v1162ori_temperature.csv',np.column_stack([bjd[ok],tem]),delimiter=',',fmt='%.6f',header='BJD_TDB,temperature_K',comments='')
