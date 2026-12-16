"""Light curves and pixel cutouts of the flagged stars. Usage: python3 check_candidates.py"""
import numpy as np,glob,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from astropy.io import fits
z=np.load('photometry.npz'); L=np.load('lightcurves.npz'); C=[2818919188214882176,2818420697130450816,2818747870559496320,2819131256519759488,2817537613198686592]; f=z['files']; ra,de=L['cat'][:,0],L['cat'][:,1]
fig,ax=plt.subplots(len(C),5,figsize=(13,13))
for q,c in enumerate(C):
    i=np.where(L['ids']==c)[0][0]; s=np.hypot((ra-ra[i])*np.cos(np.radians(de[i])),de-de[i])*3600; o=np.argsort(s)[1:3]
    print(c,'G %.2f'%L['cat'][i,2],'RA %.4f Dec %.4f'%(ra[i],de[i]),'pixel',np.round(np.nanmedian(z['pos'][:,i],0)*2),'nearest',[(round(s[j]),round(L['cat'][j,2],1)) for j in o]); print('  10-frame means',np.round(np.nanmean(L['R'][:160,i].reshape(16,10),1)-np.nanmedian(L['R'][:,i]),3))
    print('  red/blue change',[np.round(-2.5*np.log10(np.nanmean(z['flux'][120:160,i,h,2])/np.nanmean(z['flux'][:40,i,h,2]))+2.5*np.log10(np.nanmedian(np.nanmean(z['flux'][120:160,:,h,2],0)/np.nanmean(z['flux'][:40,:,h,2],0))),3) for h in (0,1,2)])
    for a,n in zip(ax[q],(5,45,85,125,155)):
        x,y=np.nan_to_num(z['pos'][n,i]*2); x,y=int(x),int(y); d=fits.open(f[n],memmap=False)[0].data[max(0,y-40)//2*2:y+40,max(0,x-40)//2*2:x+40].astype(float); d=d[:d.shape[0]//2*2,:d.shape[1]//2*2]; d=(d[::2,1::2]+d[1::2,::2])/2 if d.size else np.zeros((2,2)); a.imshow(np.arcsinh((d-np.median(d))/40),cmap='gray'); a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig('/private/tmp/claude-501/s/512256174912/scratchpad/cand.png',dpi=70)
fig=plt.figure(figsize=(14,9.4)); F=sorted(glob.glob('/Volumes/Jiamu12/asiair_data/Dec_13_2026/Plan/Light/IC 1472/Light*_thn.jpg')); 
for j,n in enumerate((0,60,110,160)): a=fig.add_subplot(2,2,j+1); a.imshow(plt.imread(F[n])); a.axis('off')
plt.tight_layout(); plt.savefig('/private/tmp/claude-501/s/512256174912/scratchpad/thn.png',dpi=80)
