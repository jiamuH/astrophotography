"""DY Pegasi light curve with a periodic (Fourier) model at the catalogue period -> plots/dy_peg_model.png. Needs lightcurves.npz from analyse.py. Usage: python3 plot_model.py"""
import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from scipy.optimize import minimize_scalar
P=.07292611*24; L=np.load('lightcurves.npz'); k=np.where(L['ids']==2818568340927037056)[0][0]; t=(L['hjd']-L['hjd'][0])*24; y=L['R'][:,k]
A=lambda t,n,P=P:np.column_stack([np.ones(len(t))]+[f(2*np.pi*j*t/P) for j in range(1,n+1) for f in (np.sin,np.cos)])
def fit(n,P=P,t=t,y=y): c=np.linalg.lstsq(A(t,n,P),y,rcond=None)[0]; return c,y-A(t,n,P)@c
bic={}
for n in range(1,8): r=fit(n)[1]; bic[n]=len(y)*np.log((r**2).mean())+(2*n+1)*np.log(len(y)); print('%d waves: scatter about the model %.4f mag, information criterion %.1f'%(n,r.std(ddof=2*n+1),bic[n]))
n=min(bic,key=bic.get); c,r=fit(n); g=np.linspace(0,P,20001); m=A(g,n)@c; a,b=g[m.argmin()],g[m.argmax()]; print('chosen',n,'waves; V %.3f to %.3f, range %.3f'%(m.min(),m.max(),np.ptp(m)))
def shape(c,P=P): m=A(g,n,P)@c; a,b=g[m.argmin()],g[m.argmax()]; return a*60,((a-b)%P)*60,np.ptp(m)
rng=np.random.default_rng(1); bs=[]; CB=[]
for _ in range(500):
    s=np.concatenate([r[i:i+8] for i in rng.integers(0,len(r)-7,len(r)//8+1)])[:len(r)]; CB.append(fit(n,y=A(t,n)@c+s)[0]); bs.append(shape(CB[-1]))
e=np.std(bs,0); s=shape(c); print('maximum %.1f +/- %.1f min after first frame middle; rise %.0f +/- %.0f min, fall %.0f min of %.1f; range %.3f +/- %.3f'%(s[0],e[0],s[1],e[1],P*60-s[1],P*60,s[2],e[2]))
h=lambda f:[(g[np.where(d)[0][0]]) for d in (f,)]; mid=(m.max()+m.min())/2; print('brighter than half-way for %.0f%% of the cycle'%(100*(m<mid).mean()))
q=minimize_scalar(lambda p:(fit(n,p)[1]**2).sum(),bounds=(1.6,1.9),method='bounded').x; print('period left free: %.2f min (catalogue %.2f)'%(q*60,P*60)); print('wave sizes relative to the first',[round(float(np.hypot(*c[2*j-1:2*j+1])/np.hypot(*c[1:3])),3) for j in range(1,n+1)])
Z=np.load('photometry.npz'); f=Z['flux'][...,list(Z['radii']).index(5)]; mg=-2.5*np.log10(np.where(f>0,f,np.nan)); G=L['cat'][:,2]; bp=L['cat'][:,3]-L['cat'][:,4]; use=(G>9)&(G<11.5)&(bp<1.1)&(L['peak']<50000)&(L['rms']<.03); use[k]=False
br=mg[:,:,2]-mg[:,:,0]; d=br[:,k]-np.nanmedian(br[:,use]-np.nanmedian(br[:,use],0),1); ph=((t-a)/P)%1; print('blue minus red: at maximum %.3f, at minimum %.3f, error about %.3f'%(np.nanmean(d[(ph<.08)|(ph>.92)]),np.nanmean(d[abs(ph-(b-a)/P%1)<.08]),np.nanstd(np.diff(d))/2**.5/22**.5))
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
fig,(ax,rx)=plt.subplots(2,1,figsize=(11,9),sharex=True,gridspec_kw=dict(height_ratios=[3,1],hspace=0)); x=np.linspace(-.05,2.35,2000); ax.plot(t,y,'o',color='C3',ms=5,alpha=.7,label=r'$\rm DY~Pegasi$'); lo,hi=np.percentile(np.array([A(x,n)@v for v in CB]),[15.87,84.13],0); print('1 sigma half width of the model: median %.4f, largest %.4f mag'%(np.median(hi-lo)/2,(hi-lo).max()/2)); ax.fill_between(x,lo,hi,color='C0',alpha=.55,lw=0,zorder=3); ax.plot(x,A(x,n)@c,'k-',lw=1.2,zorder=4,label=r'$\rm Periodic~model~(%d~harmonics)$'%n)
ax.set_xlim(-.05,2.35); ax.set_ylim(10.64,9.93); ax.set_ylabel(r'$V~\rm [mag]$'); ax.legend(fontsize=14,loc='upper center')
mid=A(x,n)@c; rx.fill_between(x,lo-mid,hi-mid,color='C0',alpha=.55,lw=0,zorder=1); rx.axhline(0,color='k',lw=1.2,zorder=2); rx.plot(t,r,'o',color='C3',ms=5,alpha=.7,zorder=3); rx.set_ylim(.045,-.045); rx.set_yticks([-.03,0,.03])
rx.set_ylabel(r'$\rm Residual~[mag]$'); rx.set_xlabel(r'$\rm Time~since~first~frame~[hours]$'); fig.align_ylabels()
for a_ in (ax,rx): a_.minorticks_on(); a_.tick_params(which='both',direction='in',top=True,right=True); a_.tick_params(which='major',length=10,width=1.5); a_.tick_params(which='minor',length=5,width=1)
plt.tight_layout(); fig.subplots_adjust(hspace=0); plt.savefig('plots/dy_peg_model.png',dpi=200)
z1=np.corrcoef(r[:-1],r[1:])[0,1]; print('residual scatter %.4f mag, largest %.3f, correlation between neighbouring frames %.2f (chance level %.2f)'%(r.std(),abs(r).max(),z1,1/len(r)**.5)); print('scatter near maximum %.4f, near minimum %.4f'%(r[y<10.15].std(),r[y>10.45].std()))
