"""Does the red excess (red minus green) of the stack follow hydrogen-alpha surveys?"""
import os,subprocess,numpy as np; from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import gaussian_filter,map_coordinates,median_filter
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
b=np.load('rcastro/blocks.npy'); n=16; H,W=b.shape[1:]; pm=2.07*n/60; w=WCS(fits.getheader('ngc1999_stack.fits'),naxis=2); y,x=np.mgrid[:H,:W]; ra,dec=w.all_pix2world(x*n+n/2+45,y*n+n/2+40,0)
M={}
for k,h in {'SHASSA hydrogen-alpha, continuum removed':'ov-gso/P/SHASSA','Finkbeiner hydrogen-alpha':'CDS/P/Finkbeiner'}.items():
    f='rcastro/map_%s.fits'%k.split()[0]
    if not os.path.exists(f): subprocess.run(['curl','-s','-m','25','-o',f,'https://alasky.cds.unistra.fr/hips-image-services/hips2fits?hips=%s&width=600&height=450&fov=4.5&projection=TAN&coordsys=icrs&ra=84.1&dec=-6.8&format=fits'%h])
    d=fits.open(f)[0]; i=WCS(d.header,naxis=2).all_world2pix(ra,dec,0); v=np.squeeze(d.data).astype(float); print(k,d.header.get('BUNIT'),np.nanpercentile(v,[5,50,95]).round(1)); M[k]=median_filter(map_coordinates(np.nan_to_num(v),[i[1],i[0]],order=1),9)
red=median_filter(b[0]-b[1],9); blue=median_filter(b[2]-b[1],9); grn=median_filter(b[1],9)
sm=lambda a,s:gaussian_filter(a,s/pm/2.355); ok=(y*n>900)&(y<H-10)&(x>10)&(x<W-10); P=np.stack([np.ones(H*W),x.ravel()/W,y.ravel()/H],1)
def res(a): q=np.linalg.lstsq(P[ok.ravel()],a[ok],rcond=None)[0]; return a-(P@q).reshape(H,W)
for k,m in M.items():
    for lab,c in (('red-green',red),('blue-green',blue),('green',grn)):
        for nm,f in (('smooth 8 arcmin, tilt removed',lambda a:res(sm(a,8))),('patches 8-40 arcmin',lambda a:sm(a,8)-sm(a,40))):
            p,q=f(c),f(m); o=np.corrcoef(p[ok],q[ok])[0,1]; N=[np.corrcoef(p[ok],np.roll(qq,(dy,dx),(0,1))[ok])[0,1] for qq in (q[:,::-1],q) for dy in (0,60,120) for dx in range(60,W-60,50)]; print('%-12s %-10s %-30s correlation %.2f (chance scatter %.2f)'%(k.split()[0],lab,nm,o,np.std(N)))
    r=lambda a,X,Y:a[int(Y*2.612/n)-4:int(Y*2.612/n)+5,int(X*2.612/n)-4:int(X*2.612/n)+5].mean()
    for nm,(X,Y) in {'Orion red':(1200,60),'above NGC 1999':(1190,690),'left bottom':(300,1350),'left middle':(150,800),'near 49 Ori':(860,1100),'right dark':(2100,700),'right bottom':(2200,1450)}.items(): print('   %-16s map %.1f'%(nm,r(m,X,Y)))
f,ax=plt.subplots(1,3,figsize=(27,6))
for a,(k,v) in zip(ax,[('stack: red minus green',sm(red,5))]+[(k,sm(m,3)) for k,m in M.items()]): a.imshow(v,cmap='gray',vmin=np.percentile(v[60:],2),vmax=np.percentile(v[60:],98)); a.set_title(k,fontsize=20); a.axis('off')
plt.tight_layout(); plt.savefig('plots/check_halpha.png',dpi=70)
print('--- well below Orion only, column pattern removed ---')
m=M['SHASSA hydrogen-alpha, continuum removed']/10   # deci-Rayleigh -> Rayleigh
def cl(c): c=c-np.median(c[90:],0)[None]; return c
for ymin in (1500,1900):
    ok=(y*n>ymin)&(y<H-10)&(x>10)&(x<W-10)
    for lab,c in (('red-green',red),('blue-green',blue),('green',grn)):
        g=lambda a:sm(a,8)-sm(a,40); p,q=g(cl(c)),g(cl(m)); o=np.corrcoef(p[ok],q[ok])[0,1]; N=[np.corrcoef(p[ok],np.roll(qq,dx,1)[ok])[0,1] for qq in (q[:,::-1],q,q[::-1]) for dx in range(50,W-50,25)]
        print('rows below %d: %-10s correlation %.2f (chance scatter %.2f), slope %.4f counts per Rayleigh'%(ymin,lab,o,np.std(N),np.polyfit(q[ok],p[ok],1)[0]))
o=(y*n<700)&(m>400)&(m<3000); s=np.polyfit(m[o],red[o],1); print('Orion edge: red excess %.4f counts per Rayleigh -> 100 Rayleigh = %.2f counts'%(s[0],100*s[0]))
print('typical hydrogen-alpha below Orion (Rayleigh, 5/50/95%%): %s'%np.percentile(m[y*n>1500],[5,50,95]).round(0)); print('red-green large-scale range left to right (counts):',[float(round(np.median(red[95:,i:i+38]),2)) for i in range(0,W-38,48)])
