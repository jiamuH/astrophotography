"""Quasar figure: RGB, B, G, R close-ups from the 70 min stack, with the spectral energy distribution below."""
import os, numpy as np, matplotlib.pyplot as plt
from astropy.io import fits
import astropy.units as u
from dust_extinction.parameter_averages import F99
import gaia_calibration as sp
m=sp.m; Z=3.71; HW=25; SCALE=4.131; qx,qy=m.qx,m.qy
BLUE,GREEN,RED='#2f6fe0','#1f9e4a','#d62728'
# ---------- images
med=np.median(m.full,(1,2)); sd=np.array([1.4826*np.median(abs(c-v)) for c,v in zip(m.full,med)]); z=(m.full-med[:,None,None])/sd[:,None,None]
st=lambda v:(np.arcsinh((v+2).clip(0)/4)/np.arcsinh(14/2)).clip(0,1)
fig=plt.figure(figsize=(20,14)); gs=fig.add_gridspec(2,4,height_ratios=[1,1.7],left=.075,right=.985,top=.99,bottom=.07,wspace=.03,hspace=.06)
for k,(name,c,col) in enumerate([('RGB',None,'w'),('B',2,'#8fbcff'),('G',1,'#7dea95'),('R',0,'#ff8a8a')]):
    ax=fig.add_subplot(gs[0,k]); ax.imshow(np.moveaxis(st(z),0,-1) if c is None else st(z[c]),cmap=None if c is None else 'gray',vmin=0,vmax=1,interpolation='none')
    for a,b in (([qx+3,qx+7],[qy,qy]),([qx,qx],[qy+3,qy+7])): ax.plot(a,b,color='red',lw=2.5)
    ax.text(.04,.96,r'$\rm %s$'%name,transform=ax.transAxes,color=col,va='top',fontsize=26)
    if c is None:
        ax.text(qx+2,qy+8,r'$\rm J0341{+}1720$',color='red',va='top',ha='left'); L=60/SCALE
        ax.plot([qx-22,qx-22+L],[qy+22]*2,color='w',lw=3); ax.text(qx-22+L/2,qy+21,r'$\rm 1~arcmin$',color='w',ha='center',va='bottom')
    else: f,s,_,_=m.analyse(m.full[c]); ax.text(.96,.96,r'$\rm S/N=%.1f$'%(f[m.Q]/s),transform=ax.transAxes,color='w',ha='right',va='top')
    ax.set_xlim(qx-HW,qx+HW); ax.set_ylim(qy+HW,qy-HW); ax.set_xticks([]); ax.set_yticks([])
# ---------- photometry: (wavelength [micron], magnitude, error, zero point [Jy])
AB=3631.
published={'Gaia':('D','#8c564b',[(.5110,17.320,.008,AB*10**(-.4*.0155)),(.6218,16.690,.003,AB*10**(-.4*.1136)),(.7769,15.942,.006,AB*10**(-.4*.3561))]),
 'Pan{-}STARRS':('o','k',[(.4866,17.671,.011,AB),(.6215,16.649,.019,AB),(.7545,16.348,.008,AB),(.8679,16.218,.015,AB),(.9633,16.185,.008,AB)]),
 '2MASS':('s','#7b3fa0',[(1.235,15.166,.045,1594.),(1.662,14.524,.046,1024.),(2.159,13.833,.063,666.7)])}
def lamflam(l,mag,zp): return zp*10**(-.4*mag)*1e-23*2.998e14/l          # lambda F_lambda [erg/s/cm^2]
ax=fig.add_subplot(gs[1,:])
# ---------- published spectrum (Schindler et al. 2021), with the Milky Way dust they removed (A_V=0.45, R_V=3.1) put back
wave,fl,er,seg=np.loadtxt('published_spectrum.txt').T; dust=lambda x:F99(Rv=3.1).extinguish(x*u.micron,Av=0.45)
spec_l=wave/1e4; spec_f=fl*1e-17*dust(spec_l)                  # observed F_lambda [erg/s/cm^2/A]
first=True
for i in np.unique(seg):
    k=seg==i; edges=np.exp(np.arange(np.log(spec_l[k].min()),np.log(spec_l[k].max()),1/400)); j=np.digitize(spec_l[k],edges)   # bins of resolution 400
    bl=np.array([spec_l[k][j==q].mean() for q in np.unique(j)]); bf=np.array([spec_f[k][j==q].mean() for q in np.unique(j)])
    y=bl*1e4*bf; ax.plot(bl,np.where(y>0,y,1e-16),color='0.35',lw=1.6,zorder=1,drawstyle='steps-mid',label=r'$\rm Observed~spectrum~(Schindler~et~al.~2021)$' if first else None); first=False
for n,(mk,col,pts) in published.items():
    q=np.array(pts); y=lamflam(q[:,0],q[:,1],q[:,3]); ax.errorbar(q[:,0],y,yerr=y*q[:,2]/1.0857,fmt=mk,color=col,ms=11,mec='k',capsize=7,elinewidth=2.5,capthick=2.5,label=r'$\rm %s$'%n,zorder=3)
phot=sp.run(); first=True   # Gaia-spectrum calibration
for n,col in (('B',BLUE),('G',GREEN),('R',RED)):
    lam,mag,err=phot[n]; y=lamflam(lam,mag,AB); ax.plot(lam,y,'*',color=col,ms=42,mec='k',mew=1.6,ls='none',zorder=5,label=r'$\rm This~stack~(B,~G,~R)$' if first else None)
    ax.errorbar(lam,y,yerr=y*err/1.0857,fmt='none',ecolor='k',elinewidth=4,capsize=13,capthick=4,zorder=6); first=False
for n,r,yt in ((r'Ly\alpha',1215.67,0),(r'C~{\scriptstyle IV}',1549,0),(r'C~{\scriptstyle III]}',1909,0),(r'Mg~{\scriptstyle II}',2799,0),(r'H\beta',4861,0)):
    x=r*(1+Z)/1e4; ax.axvline(x,color='0.8',lw=1,zorder=0); ax.text(x*1.012,.97,r'$\rm %s$'%n,transform=ax.get_xaxis_transform(),color='0.35',va='top',fontsize=16)
# ---------- camera response curves (Sony IMX571 colour sensor, Siril database), linear scale along the bottom of the panel
import json
resp={c['channel'][0]:(np.array(c['wavelength']['value'])/1e3,np.array(c['values']['value'])) for c in json.load(open('sony_imx571_response.json'))}
for n,col in (('B',BLUE),('G',GREEN),('R',RED)):
    x,t=resp[n]; o=np.argsort(x); x,t=x[o],t[o].clip(0)
    ax.fill_between(x,0,.24*t,transform=ax.get_xaxis_transform(),color=col,alpha=.25,lw=0,zorder=0); ax.plot(x,.24*t,transform=ax.get_xaxis_transform(),color=col,lw=2,zorder=2)
ax.text(.72,.10,r'$\rm Camera~response~(IMX571~B,~G,~R)$',transform=ax.get_xaxis_transform(),fontsize=16,color='0.25',va='center')
for nm,c,hw,(l0,mag,_,zp) in [('Pan-STARRS r',.62,.06,published['Pan{-}STARRS'][2][1]),('Pan-STARRS g',.485,.06,published['Pan{-}STARRS'][2][0])]+[('2MASS '+q,r[0],d,r) for q,r,d in zip('JHK',published['2MASS'][2],(.08,.12,.13))]:
    k=abs(spec_l-c)<hw; print('%s: spectrum / photometry = %.2f'%(nm,np.mean(spec_l[k]*1e4*spec_f[k])/lamflam(l0,mag,zp)))
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(.4,2.5); ax.set_ylim(4e-13,1.6e-11)
ax.set_xticks([.4,.5,.6,.7,.8,1,1.5,2,2.5]); ax.set_xticklabels([r'$%s$'%s for s in ('0.4','0.5','0.6','0.7','0.8','1','1.5','2','2.5')]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlabel(r'$\rm Observed~wavelength~[\mu m]$',fontsize=24); ax.set_ylabel(r'$\lambda F_{\lambda}~\rm [erg~s^{-1}~cm^{-2}]$',fontsize=24)
ax.tick_params(which='major',direction='in',top=True,right=True,length=10,width=1.5); ax.tick_params(which='minor',direction='in',top=True,right=True,length=5,width=1)
ax.legend(fontsize=14,loc='lower right',markerscale=.6); fig.savefig('plots/quasar_stack_rgb_channels.png',dpi=150)
