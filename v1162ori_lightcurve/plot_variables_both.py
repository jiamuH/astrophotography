"""Variable stars of the NGC 1999 field, both nights on one time axis with the daytime gap cut out -> plots/field_variables_lightcurves_both.png
Needs field_variables_night1.npz and _night2.npz from plot_variables.py --night 1|2. The nights share one brightness scale, tied by the comparison stars."""
import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator,CubicSpline; from scipy.optimize import least_squares
N=[np.load('field_variables_night%d.npz'%i) for i in (1,2)]; D0=(N[1]['bjd0']-N[0]['bjd0'])*24; print('night 2 starts %.3f h after night 1'%D0)
# tie the nights: zero point, colour and position terms from the comparison stars of both nights
a,b=N; d=b['med']-a['med']; P0=a['pos'].mean(0); A=np.column_stack([np.ones(len(d)),a['col']-.8,a['pos']-P0]); use=a['use']&b['use']&np.isfinite(d); g=use.copy()
for _ in range(6): c=np.linalg.lstsq(A[g],d[g],rcond=None)[0]; r=d-A@c; s=1.4826*np.median(abs(r[g])); g=use&(abs(r)<3*s)
print('brightness scales tied with %d stars, scatter %.4f mag'%(g.sum(),s)); tie=A@c
nm=list(a['names']); Y={}
for i,n in enumerate(nm):
    y=np.concatenate([a['y'][i],b['y'][i]-tie[b['star'][i]] if b['star'][i]==a['star'][i] else b['y'][i]*np.nan]); t=np.concatenate([a['t'],b['t']+D0]); e=np.concatenate([a['e'][i],b['e'][i]]); k=np.isfinite(y); m=np.average(y[k]); Y[n]=(t[k],y[k]-m,e[k])
    q=[y[:len(a['t'])],y[len(a['t']):]]; print('%-20s mean brightness change night 1 to night 2: %+.3f mag (positive = fainter)'%(n,np.nanmean(q[1])-np.nanmean(q[0])))
# TYC 5333-24-1, from the light curves of every star (all_night1.npz, all_night2.npz from check_v1643.py)
j=np.where(a['ids']==3016449200924716032)[0][0]; t=[];y=[];e=[]
for n,nb in ((0,10),(1,4)):
    f=np.load('all_night%d.npz'%(n+1)); v=f['y'][:,j]-tie[j]*n; m=np.nanmedian(v); v=np.where(abs(v-m)<6*1.4826*np.nanmedian(abs(v-m)),v,np.nan); K=len(v)//nb; B=v[:K*nb].reshape(K,nb); t+=list(f['t'][:K*nb].reshape(K,nb).mean(1)+D0*n); y+=list(np.nanmean(B,1)); e+=[np.nanmedian(np.nanstd(B,1,ddof=1))/nb**.5]*K
t,y,e=map(np.array,(t,y,e)); Y['TYC']=(t,y-y.mean(),e)
G=[np.linspace(0,a['t'][-1]+.05,400),np.linspace(D0,D0+b['t'][-1]+.05,400)]; M={}
def harm(P,n,nights=False): return lambda t:np.column_stack([np.ones(len(t))]+[f(2*np.pi*k*t/P) for k in range(1,n+1) for f in (np.sin,np.cos)])
def line(t): q=t>12; return np.column_stack([~q,q,np.where(q,0,t),np.where(q,t-D0,0)]).astype(float)
for n,f in (('V1162~Ori',harm(1.8889,2)),('V1643~Ori',harm(.07303*24,1)),('TYC',harm(.597*24,1)),('BF Ori',line),('steady',lambda t:np.ones((len(t),1)))):
    t,y,e=Y[n]; e=np.maximum(e,np.median(e)); c=np.linalg.lstsq(f(t)/e[:,None],y/e,rcond=None)[0]
    if n=='steady': c=[np.median(y)]
    M[n]=[f(x)@c for x in G]; print('%-20s scatter about the model %.4f mag'%(n,np.std(y-f(t)@c)))
g_=np.load('contact_grid.npz'); ph=abs(g_['phase']); Pb=.5174553*24; F=-2.5*np.log10(g_['flux']); F-=F.min(-1,keepdims=True); t,y,e=Y['ASAS J053121-0723.7']; e=np.maximum(e,np.median(e)); best=None
for ec in (0,1):
    I=RegularGridInterpolator((np.log(g_['q']),g_['inc'],g_['fill']),F[:,:,:,ec])
    def curve(p,x): w=abs((x-p[3]+Pb/2)%Pb-Pb/2)/Pb; return CubicSpline(ph,I(p[None,:3])[0],bc_type=((1,0.),'not-a-knot'))(w)+p[4]
    for q0 in (.1,.2,.4):
        for i0 in (70,80,87):
            r=least_squares(lambda p:(curve(p,t)-y)/e,[np.log(q0),i0,.5,.75,-.17],bounds=([np.log(.08),66,.1,.4,-.6],[np.log(.7),90,.9,1.1,.3]),x_scale=[.3,5,.3,.05,.05],diff_step=1e-3)
            if best is None or r.cost<best[0]: best=(r.cost,r.x,[curve(r.x,x) for x in G],np.std(curve(r.x,t)-y))
M['ASAS J053121-0723.7']=best[2]; print('eclipsing binary: one model for both nights, mid-eclipse %.3f h, scatter %.4f mag, largest phase used %.2f of grid %.2f'%(best[1][3],best[3],max(abs((t-best[1][3]+Pb/2)%Pb-Pb/2))/Pb,ph.max()))
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
fig,ax=plt.subplots(figsize=(15,12)); cut=D0-(G[0][-1]+.45); X=lambda t:np.where(t>12,t-cut,t); mid=G[0][-1]+.225
for n,cl,lab,off in (('V1162~Ori','C3',r'$\rm V1162~Ori~(pulsating)$',0),('ASAS J053121-0723.7','C0',r'$\rm ASAS~J053121{-}0723.7~(eclipsing~binary)$',.24),('BF Ori','C1',r'$\rm BF~Ori~(young~star)$',.60),('V1643~Ori','C2',r'$\rm V1643~Ori~(pulsating)$',.84),('TYC','C4',r'$\rm TYC~5333{-}24{-}1~(spotted~star)$',.98),('steady','0.35',r'$\rm Steady~star$',1.12)):
    t,y,e=Y[n]; ax.errorbar(X(t),y+off,yerr=e,fmt='o',color=cl,ms=6,capsize=4,elinewidth=1.8,label=lab)
    for x,m in zip(G,M[n]): ax.plot(X(x),m+off,'k-',lw=2,zorder=1)
ax.plot([],[],'k-',lw=2,label=r'$\rm Models$'); ax.set_ylim(1.24,-.32); ax.set_xlim(-.15,X(G[1][-1:])[0]+.15)
for s_ in (-.04,.04):      # mark the cut
    for y_ in (0,1): ax.plot([mid+s_-.03,mid+s_+.03],[y_-.012,y_+.012],transform=ax.get_xaxis_transform(),color='k',lw=2,clip_on=False)
ax.axvline(mid,color='0.6',lw=1.5,ls=':'); T=np.concatenate([np.arange(0,3.01,.5),np.arange(24,27.01,.5)]); ax.set_xticks(X(T)); ax.set_xticklabels([r'$%g$'%v for v in T]); mi=np.concatenate([np.arange(0,3.05,.1),np.arange(23.9,27.05,.1)]); ax.set_xticks(X(mi),minor=True); ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator())
for x,l in ((1.5,r'$\rm 12~December$'),(X(np.array([D0+1.55]))[0],r'$\rm 13~December$')): ax.text(x,1.215,l,ha='center',fontsize=18)
ax.set_xlabel(r'$\rm Time~since~first~frame~of~12~December~[hours]$'); ax.set_ylabel(r'$\rm Relative~magnitude~+~offset~[mag]$'); ax.tick_params(which='both',direction='in',top=True,right=True); ax.tick_params(which='major',length=10,width=1.5); ax.tick_params(which='minor',length=5,width=1); ax.legend(fontsize=14,loc='upper center',ncol=3)
plt.tight_layout(); plt.savefig('plots/field_variables_lightcurves_both.png',dpi=200); print('saved plots/field_variables_lightcurves_both.png')
