"""Cross-correlation between the blue, green and red light curves -> plots/v1162ori_cross_correlation.png
Interpolated cross-correlation, normalised within the overlap at each lag. Positive lag: the second colour peaks later.
Lags within 1.5 minutes of zero are skipped when locating the peak, because noise shared by the channels in a frame adds a spike there."""
import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
d=np.genfromtxt('v1162ori_lightcurve_rgb.csv',delimiter=',',names=True); t=(d['BJD_TDB']-d['BJD_TDB'][0])*1440; n=len(t)
Y={c:d[c+'_relative_mag'] for c in ('blue','green','red')}; P=1.8885*60; w=2*np.pi*t/P
LAG=np.arange(-90,91)*.5; FITS=(abs(LAG)<20)&(abs(LAG)>1.5)
def half(a,b,L):     # correlate a(t) with b(t+L), interpolating b
    r=np.empty(len(L))
    for i,l in enumerate(L):
        g=(t+l>=t[0])&(t+l<=t[-1]); r[i]=np.corrcoef(a[g],np.interp(t[g]+l,t,b))[0,1]
    return r
def ccf(a,b,L=LAG): return (half(a,b,L)+half(b,a,-L))/2
def peak(r):
    c=np.polyfit(LAG[FITS],r[FITS],4); x=np.linspace(-15,15,6001); return x[np.argmax(np.polyval(c,x))]
def model(v,shift=0):
    D=lambda w:np.column_stack([np.ones(n),np.sin(w),np.cos(w),np.sin(2*w),np.cos(2*w)]); return D(w-2*np.pi*shift/P)@np.linalg.lstsq(D(w),v,rcond=None)[0]
M={c:model(v) for c,v in Y.items()}; R={c:Y[c]-M[c] for c in Y}; rng=np.random.default_rng(4)
def blocks(B=15): return np.concatenate([np.arange(a,a+B) for a in rng.integers(0,n-B,n//B+1)])[:n]
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
fig,ax=plt.subplots(figsize=(10,7.5))
for a,b,col in (('blue','green','C0'),('green','red','C1'),('blue','red','C3')):
    r=ccf(Y[a],Y[b]); p=peak(r); S=[]
    for _ in range(150):
        j=blocks(); S.append(peak(ccf(M[a]+R[a][j],M[b]+R[b][j])))
    noiseless=peak(ccf(M[a],M[b])); same=[]; three=[]
    for _ in range(40):
        j=blocks(); same.append(peak(ccf(M[a]+R[a][j],M[a]*.8+R[b][j]))); three.append(peak(ccf(M[a]+R[a][j],model(Y[a],3)*.8+R[b][j])))
    print('%s -> %s: peak %.2f +/- %.2f min, max correlation %.3f | noise correlation at zero lag %.2f | test: true 0 gives %.2f, true 3 gives %.2f'%(a,b,p,np.std(S),r.max(),np.corrcoef(R[a],R[b])[0,1],np.mean(same),np.mean(three)))
    ax.plot(LAG,r,color=col,lw=2.5,label=r'$\rm %s~vs~%s,~lag~%.1f\pm%.1f~min$'%(a[0].upper(),b[0].upper(),p,np.std(S))); ax.axvline(p,color=col,ls='--',lw=1.5)
r=ccf(Y['green'],Y['green']); print('green with itself: peak %.2f min'%peak(r)); ax.plot(LAG,r,color='C2',lw=2.5,label=r'$\rm G~vs~G$',zorder=1)   # reference: zero lag by construction
ax.axvline(0,color='k',ls=':',lw=1.5); ax.set_xlim(-45,45); ax.set_xlabel(r'$\rm Lag~[minutes]$'); ax.set_ylabel(r'$\rm Correlation~coefficient$')
ax.minorticks_on(); ax.tick_params(which='both',direction='in',top=True,right=True); ax.tick_params(which='major',length=8,width=1.5); ax.tick_params(which='minor',length=4,width=1); ax.legend(fontsize=14,loc='lower center')
plt.tight_layout(); plt.savefig('plots/v1162ori_cross_correlation.png',dpi=200)
