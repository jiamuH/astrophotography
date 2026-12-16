"""Light curves of the variable stars in the field that changed during the night, on one plot with a steady star for comparison.
Points average 10 frames (outliers beyond 4 sigma removed); error bars are the standard error within each average."""
from lightcurve import *
print('--- plot'); NB=4 if o.night==2 else 10; HW=4 if o.night==2 else 10; SHIFT=(2461386.853232+2*.5174553-bjd[0])*24 if o.night==2 else 0   # frames per average; two orbits of the binary later
print('frames per average',NB); R1=E[1][0][ok]; name2id={'V1162~Ori':3016425247889950080,'V1643~Ori':3016516610434284672}
for l in open('vsx.tsv'):
    q=l.split('\t')
    if q[0].strip() in ('BF Ori','ASAS J053121-0723.7'): s=np.hypot((z['cat'][:,0]-float(q[1]))*np.cos(np.radians(float(q[2]))),z['cat'][:,1]-float(q[2])); name2id[q[0].strip()]=ids[np.argmin(s)]
ix={a:np.where(ids==b)[0][0] for a,b in name2id.items()}; ix['steady']=check
def clean(j):
    v=R1[:,j]-np.nanmedian(R1[:,j]); s=np.array([np.nanmedian(v[max(0,i-HW):i+HW+1]) for i in range(len(v))]); r=v-s; return np.where(abs(r)<4*1.4826*np.nanmedian(abs(r)),v,np.nan)
def bins(v,n=NB):
    m=len(v)//n; a=v[:m*n].reshape(m,n); return np.nanmean(a,1),np.nanstd(a,1,ddof=1)/np.sqrt(np.isfinite(a).sum(1))
tb=T[:len(T)//NB*NB].reshape(-1,NB).mean(1)
j=ix['BF Ori']; dist=np.hypot(*(ref-ref[j]).T); nb=[i for i in np.argsort(dist) if use[i]][:15]; slope=lambda i:np.polyfit(tb[np.isfinite(bins(clean(i))[0])],bins(clean(i))[0][np.isfinite(bins(clean(i))[0])],1)[0]
sl=np.array([slope(i) for i in nb]); print('BF Ori fades %.4f mag per hour; 15 nearest comparison stars: mean %.4f, scatter %.4f'%(slope(j),sl.mean(),sl.std()))
def sine(i,P):
    v=clean(i); g=np.isfinite(v); A=np.column_stack([np.ones(len(T)),np.sin(2*np.pi*T/P),np.cos(2*np.pi*T/P)])[g]; c=np.linalg.lstsq(A,v[g],rcond=None)[0]; return np.hypot(*c[1:])
P=.07303*24; amp=sine(ix['V1643~Ori'],P); like=[i for i in np.where(use|(np.arange(len(ids))==check))[0] if abs(G[i]-10.18)<.6]; others=np.array([sine(i,P) for i in like])
print('V1643 Ori half-range at its known period %.4f mag; %d steady stars of similar brightness: median %.4f, largest %.4f, fraction as large %.2f'%(amp,len(like),np.median(others),others.max(),(others>=amp).mean()))
for a,i in ix.items(): b,e=bins(clean(i)); print('%-22s G %.2f range %.3f typical error %.4f chi2 per point for constant %.1f'%(a,G[i],np.nanmax(b)-np.nanmin(b),np.nanmedian(e),np.nanmean(((b-np.nansum(b/e**2)/np.nansum(1/e**2))/e)**2)))
# ---- models, fitted to the 10-frame averages
from scipy.interpolate import RegularGridInterpolator,CubicSpline
from scipy.optimize import least_squares
tt=np.linspace(T[0],T[-1],600); D={a:bins(clean(i)) for a,i in ix.items()}; D={a:(b-np.nanmean(b),np.maximum(np.where(np.isfinite(e),e,np.nanmedian(e)),(.5 if NB==10 else .8)*np.nanmedian(e))) for a,(b,e) in D.items()}; model={}
if o.night: np.savez('field_variables_night%d.npz'%o.night,bjd0=bjd[0],t=tb,ids=ids,med=np.nanmedian(R1,0),use=use,col=col,pos=z['cat'][:,:2],names=list(D),y=[D[a][0]+np.nanmean(bins(clean(ix[a]))[0])+np.nanmedian(R1[:,ix[a]]) for a in D],e=[D[a][1] for a in D],star=[ix[a] for a in D])   # for plot_variables_both.py
def linear(a,f):
    b,e=D[a]; g=np.isfinite(b); b,e,x=b[g],e[g],tb[g]; c=np.linalg.lstsq(f(x)/e[:,None],b/e,rcond=None)[0]; model[a]=f(tt)@c; print('%-20s chi2 %.1f for %d points, %d parameters'%(a,(((b-f(x)@c)/e)**2).sum(),len(b),f(x).shape[1]))
harm=lambda P,n:lambda t_:np.column_stack([np.ones(len(t_))]+[g(2*np.pi*k_*t_/P) for k_ in range(1,n+1) for g in (np.sin,np.cos)])
linear('V1162~Ori',harm(1.8885,2)); linear('V1643~Ori',harm(P,1)); linear('BF Ori',lambda t_:np.column_stack([np.ones(len(t_)),t_])); linear('steady',lambda t_:np.ones((len(t_),1)))
g_=np.load('contact_grid.npz'); ph=np.abs(g_['phase']); Pb=.5174553*24; M=-2.5*np.log10(g_['flux']); M-=M.min(-1,keepdims=True); a='ASAS J053121-0723.7'; b,e=D[a]; tB=tb[np.isfinite(b)]; e=e[np.isfinite(b)]; b=b[np.isfinite(b)]; fits=[]
for ec in (0,1):
    I=RegularGridInterpolator((np.log(g_['q']),g_['inc'],g_['fill']),M[:,:,:,ec])
    def curve(p,t_): y_=I(p[None,:3])[0]; return CubicSpline(ph,y_,bc_type=((1,0.),'not-a-knot'))(np.abs(t_-p[3])/Pb)+p[4]
    for q0 in (.1,.2,.4):
        for i0 in (72,80,87):
            r=least_squares(lambda p:(curve(p,tB)-b)/e,[np.log(q0),i0,.5,.75+SHIFT,-.17],bounds=([np.log(.08),66,.1,.4+SHIFT,-.6],[np.log(.7),90,.9,1.1+SHIFT,.3]),x_scale=[.3,5,.3,.05,.05],diff_step=1e-3); fits.append((2*r.cost,ec,r.x,curve(r.x,tt)))
fits.sort(key=lambda f_:f_[0]); model[a]=fits[0][3]
for f_ in fits[:1]+[next(x_ for x_ in fits if x_[1]!=fits[0][1])]: print('binary chi2 %.1f for %d points: %s eclipse, mass ratio %.2f, inclination %.0f, filling %.2f, mid-eclipse %.3f h'%(f_[0],len(b),('smaller star hidden','smaller star in front')[f_[1]],np.exp(f_[2][0]),*f_[2][1:4]))
best=fits[0][0]; scan=[]
for ec in (0,1):                     # which grid models are acceptable (chi2 within 6 of the best)
    for iq,q_ in enumerate(g_['q']):
        for ii,inc in enumerate(g_['inc']):
            for if_,fl in enumerate(g_['fill']):
                cs=CubicSpline(ph,M[iq,ii,if_,ec],bc_type=((1,0.),'not-a-knot')); c2=[]
                for t0 in np.arange(.55,.96,.02)+SHIFT: y_=cs(np.abs(tB-t0)/Pb); o_=np.sum((b-y_)/e**2)/np.sum(1/e**2); c2.append((((b-y_-o_)/e)**2).sum())
                scan.append((min(c2),ec,q_,inc,fl))
okm=[s_ for s_ in scan if s_[0]<best+6]; print('grid models within 6 of best: %d; mass ratios %s; inclinations %s; eclipse types %s'%(len(okm),sorted({float(s_[2]) for s_ in okm}),sorted({int(s_[3]) for s_ in okm}),{s_[1] for s_ in okm}))
fig,ax=plt.subplots(figsize=(11,10)); y0=0
for a,cl,lab,off_ in (('V1162~Ori','C3',r'$\rm V1162~Ori~(pulsating)$',0),('ASAS J053121-0723.7','C0',r'$\rm ASAS~J053121{-}0723.7~(eclipsing~binary)$',.24),('BF Ori','C1',r'$\rm BF~Ori~(young~star)$',.43),('V1643~Ori','C2',r'$\rm V1643~Ori~(pulsating)$',.52),('steady','0.35',r'$\rm Steady~star$',.59)):
    ix_=a; b,e=D[a]; ax.plot(tt,model[ix_]+off_,color='k',lw=2,zorder=1); ax.errorbar(tb,b-np.nanmean(b)+off_,yerr=e,fmt='o',color=cl,ms=6,capsize=4,elinewidth=1.8,label=lab)
ax.plot([],[],'k-',lw=2,label=r'$\rm Models$'); ax.set_ylim(.64,-.34); ax.set_xlabel(r'$\rm Time~since~first~frame~[hours]$'); ax.set_ylabel(r'$\rm Relative~magnitude~+~offset~[mag]$'); ax.minorticks_on(); ax.tick_params(which='both',direction='in',top=True,right=True); ax.tick_params(which='major',length=10,width=1.5); ax.tick_params(which='minor',length=5,width=1); ax.legend(fontsize=14,loc='upper center',ncol=2)
plt.tight_layout(); plt.savefig('plots/field_variables_lightcurves%s.png'%tag,dpi=200)
