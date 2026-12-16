"""Which stars in the field vary during the night? Matches the AAVSO variable star index (VSX) and ranks all stars by variation
between 10-frame averages, compared with steady stars of the same brightness. Saves variables.npz."""
import sys; sys.argv=['x']
from lightcurve import *
print('--- variables'); R1=E[1][0][ok]; n=len(R1)//10; fin=np.isfinite(R1).mean(0)>.95
pk=np.nanmax(peak[ok],0); B=np.array([np.nanmean(R1[i*10:i*10+10],0) for i in range(n)]); Bo=np.nanstd(B,0,ddof=1)
within=np.nanmedian([np.nanstd(R1[i*10:i*10+10],0,ddof=1) for i in range(n)],0)/10**.5
m1=fin&(pk<60000)&(Bo>0); steady=m1&~vari
gg=np.arange(7,12.6,.25); flo=np.array([np.median(Bo[steady&(abs(G-g)<.4)]) for g in gg]); ratio=Bo/np.interp(G,gg,flo)
names={}; sra,sde=z['cat'][:,0],z['cat'][:,1]
for l in open('vsx.tsv'):
    q=l.rstrip('\n').split('\t')
    try: ra_,de_=float(q[1]),float(q[2])
    except Exception: continue
    s=np.hypot((sra-ra_)*np.cos(np.radians(de_)),sde-de_)*3600; j=np.argmin(s)
    if s[j]<4: names[j]=(q[0].strip(),q[3].strip(),q[4].strip(),q[5].strip(),q[6].strip())
print('measured stars %d, saturated %d, in VSX %d, Gaia variable flag %d'%(m1.sum(),(fin&(pk>=60000)).sum(),sum(m1[j] for j in names),(m1&vari).sum()))
print('known variables:'); 
for j in sorted([j for j in names if fin[j]],key=lambda j:-ratio[j] if m1[j] else 0): print('  %-28s %-12s P=%-10s G %.2f col %.2f range %.3f scatter/typical %.1f near %d %s'%(names[j][0],names[j][1],names[j][4],G[j],col[j],np.ptp(B[:,j]),ratio[j],((sep[j]<45)&(G-G[j]<3)).sum(),'' if m1[j] else 'SATURATED'))
print('strongest not in VSX:')
for j in [j for j in np.argsort(-np.where(m1,ratio,0)) if j not in names][:15]: print('  ',ids[j],'G %.2f col %.2f range %.3f ratio %.1f blended %d pos'%(G[j],col[j],np.ptp(B[:,j]),ratio[j],((sep[j]<45)&(G-G[j]<3)).sum()),ref[j].round())
# second look: candidates that are not very red or saturated; smooth variation, aperture dependence, pixel-position dependence
print('--- candidates'); cand=[j for j in range(len(ids)) if m1[j] and col[j]<2 and G[j]<12.5 and (ratio[j]>1.55 or (j in names and names[j][1].startswith(('DSCT','EW','EB','GDOR','E '))))]
mags=lambda a:-2.5*np.log10(np.where(z['flux'][...,a]>0,z['flux'][...,a],np.nan))[:,:,1]
tr=mag[:,:,1]-E[1][0]; ot=[(mags(a)-tr)[ok] for a in (0,3)]; Th=T; rows=[]
for j in sorted(cand,key=lambda j:-ratio[j]):
    v_=R1[:,j]-np.nanmedian(R1[:,j]); g_=np.isfinite(v_); sm=np.polyfit(Th[g_],v_[g_],5); s_=np.polyval(sm,Th); rs=v_-s_
    p_=xy[ok][:,j]; A=np.column_stack([np.ones(len(v_)),p_-np.nanmean(p_,0),(p_-np.nanmean(p_,0))**2]); h_=g_&np.isfinite(p_).all(1); cf=np.linalg.lstsq(A[h_],v_[h_],rcond=None)[0]; ps=1-np.nanvar(v_[h_]-A[h_]@cf)/np.nanvar(v_[h_])
    cs=[np.corrcoef(B[:,j],[np.nanmean(q_[i*10:i*10+10,j]) for i in range(n)])[0,1] for q_ in ot]; rows.append(j)
    print('%-28s %-9s P=%-8.8s G %.2f col %.2f ratio %.1f smooth range %.3f | frame scatter %.3f | explained by pixel position %.2f | agree with radius 3, 6: %.2f %.2f | pos %s peak %d'%(names.get(j,('Gaia %d'%ids[j],))[0],names[j][1] if j in names else '-',names[j][4] if j in names else '',G[j],col[j],ratio[j],np.ptp(s_),np.nanstd(rs),ps,*cs,ref[j].round(),pk[j]))
fig,axs=plt.subplots(6,5,figsize=(26,24)); tb=Th[:n*10].reshape(n,10).mean(1)
for a_,j in zip(axs.flat,rows): a_.plot(tb,B[:,j]-np.mean(B[:,j]),'ko-',ms=4); a_.invert_yaxis(); a_.text(.03,.93,names.get(j,('Gaia %d'%ids[j],))[0].replace('_',' '),transform=a_.transAxes,fontsize=13,va='top')
plt.savefig('models/candidates.png',dpi=50)
