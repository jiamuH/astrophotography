"""Stars whose change between 12 and 13 December is confirmed in the stacked images, both nights on one cut time axis -> plots/confirmed_variables_both.png
Needs confirmed_variables.npz (check_changes_in_stacks.py). BF Ori and TYC 5333-24-1 are in field_variables_lightcurves_both.png."""
import numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
q=np.load('confirmed_variables.npz'); F=[np.load('all_night%d.npz'%n) for n in (1,2)]; D0=(F[1]['bjd0']-F[0]['bjd0'])*24; cut=D0-3.45; mid=3.22
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
fig,ax=plt.subplots(figsize=(16,18)); base=0; w=0
for k in np.argsort(q['change']):
    if q['name'][k]=='BF Ori' or q['ids'][k]==3016449200924716032: continue
    i=q['index'][k]; T=[];V=[];E=[]
    for n,(f,nb) in enumerate(zip(F,(20,8))):
        y=f['y'][:,i]-q['trend'][k]*n; m=np.nanmedian(y); y=np.where(abs(y-m)<5*1.4826*np.nanmedian(abs(y-m)),y,np.nan); K=len(y)//nb; B=y[:K*nb].reshape(K,nb); V.append(np.nanmean(B,1)); E.append(np.nanmedian(np.nanstd(B,1,ddof=1))/nb**.5); T.append(f['t'][:K*nb].reshape(K,nb).mean(1)+(D0-cut)*n)
    z=np.nanmean(V[0]); V=[v-z for v in V]; lo=min(np.nanmin(v-e) for v,e in zip(V,E)); hi=max(np.nanmax(v+e) for v,e in zip(V,E)); base+=.035-lo; cl='C%d'%(w%10); w+=1
    ax.plot([0,6.55],[base,base],color=cl,lw=1.3,ls='--',alpha=.6,zorder=1)
    for t,v,e in zip(T,V,E): ax.errorbar(t,v+base,yerr=e,fmt='o',color=cl,ms=6,capsize=4,elinewidth=1.8)
    nm=str(q['name'][k]); nm='Gaia DR3 ...'+nm[-6:] if nm.startswith('Gaia') else nm; nm=nm.replace('-','{-}').replace(' ','~').replace('...',r'\ldots '); ax.text(6.72,base+np.nanmean(V[1]),r'$\rm %s$'%nm,color=cl,fontsize=14,va='center'); base+=hi
    print(q['name'][k],q['vtype'][k],'change %+.3f'%q['change'][k])
X=np.concatenate([np.arange(0,3.01,.5),np.arange(24,27.01,.5)]); mi=np.concatenate([np.arange(0,3.05,.1),np.arange(23.9,27.05,.1)]); p=lambda v:np.where(v>12,v-cut,v)
for v in (-.04,.04):
    for h in (0,1): ax.plot([mid+v-.03,mid+v+.03],[h-.008,h+.008],transform=ax.get_xaxis_transform(),color='k',lw=2,clip_on=False)
ax.axvline(mid,color='0.6',lw=1.5,ls=':'); ax.set_xticks(p(X)); ax.set_xticklabels([r'$%g$'%v for v in X]); ax.set_xticks(p(mi),minor=True); ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator()); ax.set_ylim(base+.12,-.05); ax.set_xlim(-.15,9.5)
for x,l in ((1.5,r'$\rm 12~December$'),(5.0,r'$\rm 13~December$')): ax.text(x,base+.08,l,ha='center',fontsize=18)
ax.set_xlabel(r'$\rm Time~since~first~frame~of~12~December~[hours]$'); ax.set_ylabel(r'$\rm Relative~magnitude~+~offset~[mag]$'); ax.tick_params(which='both',direction='in',top=True,right=True); ax.tick_params(which='major',length=10,width=1.5); ax.tick_params(which='minor',length=5,width=1)
plt.tight_layout(); plt.savefig('plots/confirmed_variables_both.png',dpi=200)
