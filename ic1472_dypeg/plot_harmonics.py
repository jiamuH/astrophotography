"""DY Pegasi Fourier plots: plots/dy_peg_amplitude_spectrum.png (standard) and plots/dy_peg_harmonics.png (separate waves). Reuses plot_model.py. Usage: python3 plot_harmonics.py"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from plot_model import *
plt.close('all'); f0=24/P; T=np.ptp(t)/24; print('main frequency %.3f cycles per day, frequency resolution 1/T %.1f'%(f0,1/T))
def spectrum(v,F):
    o=[]
    for f in F: B=np.column_stack([np.ones(len(t)),np.sin(2*np.pi*f*t/24),np.cos(2*np.pi*f*t/24)]); q=np.linalg.lstsq(B,v,rcond=None)[0]; o.append(np.hypot(q[1],q[2])*1000)
    return np.array(o)
amp=lambda c:np.hypot(c[1::2],c[2::2])*1000
# phase of each wave for m = sum A_k cos(2 pi k t/P + phi_k)
phi=lambda c:np.arctan2(-c[1::2],c[2::2])
C=[]
for _ in range(1000): s=np.concatenate([r[i:i+8] for i in rng.integers(0,len(r)-7,len(r)//8+1)])[:len(r)]; C.append(fit(n,y=A(t,n)@c+s)[0])
am=amp(c); ea=np.std([amp(q) for q in C],0); p=phi(c); d=lambda p:np.array([(p[j-1]-j*p[0])%(2*np.pi) for j in range(1,n+1)]); d0=d(p); ed=np.std([(d(phi(q))-d0+np.pi)%(2*np.pi)-np.pi for q in C],0)
for j in range(n): print('wave %d: frequency %.2f per day, period %.1f min, amplitude %.1f +/- %.1f thousandths of a magnitude, ratio to first %.3f +/- %.3f, phase difference phi_k1 %.2f +/- %.2f rad'%(j+1,f0*(j+1),P*60/(j+1),am[j],ea[j],am[j]/am[0],np.std([amp(q)[j]/amp(q)[0] for q in C]),d0[j],ed[j]))
cols=['C0','C1','C2','C4','C5','C6']
def finish(ax,out): ax.minorticks_on(); ax.tick_params(which='both',direction='in',top=True,right=True); ax.tick_params(which='major',length=10,width=1.5); ax.tick_params(which='minor',length=5,width=1); plt.tight_layout(); plt.savefig(out,dpi=200); plt.close(); print('saved',out)
F=np.linspace(4,110,1500); res=spectrum(r,F); print('largest leftover amplitude %.1f at %.1f per day'%(res.max(),F[res.argmax()]))
fig,ax=plt.subplots(figsize=(11,7)); ax.plot(F,spectrum(y,F),'-',color='C3',lw=2,label=r'$\rm Data$'); ax.plot(F,res,'-',color='0.55',lw=1.5,label=r'$\rm After~subtracting~the~model$')
ax.errorbar(f0*np.arange(1,n+1),am,yerr=ea,fmt='ko',ms=8,capsize=5,elinewidth=2,label=r'$\rm Fitted~harmonics$',zorder=5)
for j in range(n): ax.axvline(f0*(j+1),color='0.85',lw=1,zorder=0); ax.text(f0*(j+1)+.8,520,r'$%sf_0$'%('' if j==0 else j+1),va='center',fontsize=18)
ax.set_yscale('log'); ax.set_ylim(.5,800); ax.set_xlim(4,110); ax.set_xlabel(r'$\rm Frequency~[day^{-1}]$'); ax.set_ylabel(r'$\rm Amplitude~[10^{-3}~mag]$'); ax.legend(fontsize=14,loc='upper right',bbox_to_anchor=(1,.9)); finish(ax,'plots/dy_peg_amplitude_spectrum.png')
fig,ax=plt.subplots(figsize=(11,7)); x=np.linspace(-.5,1,1500); t0=a; ph=((t-t0)/P+.5)%1-.5; 
for s in (0,1): q=ph+s; g_=q<=1; ax.plot(q[g_],y[g_]-c[0],'o',color='0.6',ms=4,label=r'$\rm DY~Pegasi$' if s==0 else None)
ax.plot(x,A(x*P+t0,n)@c-c[0],'k-',lw=2.5,label=r'$\rm Sum~of~all~waves$')
for j in range(n): w=A(x*P+t0,n)[:,2*j+1:2*j+3]@c[2*j+1:2*j+3]; ax.plot(x,w,'-',color=cols[j],lw=2 if j<4 else 1.3,label=r'$%sf_0$'%('' if j==0 else j+1))
ax.set_xlim(-.5,1); ax.set_ylim(.36,-.56); ax.set_xlabel(r'$\rm Pulsation~phase~(0=maximum~light)$'); ax.set_ylabel(r'$\Delta V~\rm [mag]$'); ax.legend(fontsize=14,ncol=4,loc='upper center'); finish(ax,'plots/dy_peg_harmonics.png')
