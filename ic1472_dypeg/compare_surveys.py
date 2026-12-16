"""UGCA 436: our stack beside public surveys, same 4 arcmin patch, north up -> plots/ugca436_surveys.png. Uses stack_field.fits, or the test stack with --test."""
import sys,io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from plot_galaxies import *
x,y=map(float,w.all_world2pix(347.49958,18.44806,0)); R=58; t=stamp(x,y,R,1.6)*bal[:,None,None]; t-=np.median(t,(1,2))[:,None,None]; s=1.4826*np.median(abs(t.mean(0)-np.median(t.mean(0)))); N=int(h[0].header['NCOMBINE'])
P=[(r'FC{-}60CB~(60~mm,~%.0f~min)'%(N*.75),rgb(t,-3*s,3.5*s,60*s),'lower')]+[(n,plt.imread('surveys/%s.jpg'%f),'upper') for n,f in (('DSS~(photographic~plates)','dss'),('SDSS~(2.5~m)','sdss'),('Pan{-}STARRS~(1.8~m)','ps1'),('Legacy~Survey~DR9','legacy'),('GALEX~(ultraviolet)','galex'))]
fig,ax=plt.subplots(2,3,figsize=(15,10))
for a,(n,q,o) in zip(ax.flat,P): a.imshow(q,origin=o,extent=(0,4,0,4)); a.set_xticks([]); a.set_yticks([]); a.text(.04,.96,r'$\rm %s$'%n,transform=a.transAxes,color='w',va='top',fontsize=20,bbox=dict(fc='k',ec='none',alpha=.5,pad=3)); a.plot([2.8,3.8],[.2,.2],'w',lw=3)
ax[0,0].text(3.3,.27,r'$\rm 1~arcmin$',color='w',ha='center',va='bottom',fontsize=16); plt.subplots_adjust(left=.005,right=.995,top=.995,bottom=.005,wspace=.015,hspace=.015); fig.savefig('plots/ugca436_surveys.png',dpi=200); print('saved')
