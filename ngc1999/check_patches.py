"""Are the faint light/dark patches real? Compare the two nights (independent data, field rotated by 2 degrees) at several patch sizes."""
import sys; import numpy as np; from astropy.io import fits; from scipy.ndimage import gaussian_filter,maximum_filter,zoom
m=40; L=lambda n:np.nan_to_num(fits.getdata(n).astype('f4')); cut=lambda a:a[...,m:-m,m:-m]
A,B=[cut(L(n)) for n in (sys.argv[1] if len(sys.argv)>1 else 'ngc1999_newflat.fits','ngc1999_night2.fits')]
print(A.shape,B.shape); g=lambda a:a[1]
R=lambda n:fits.getdata('rcastro/%s.fits'%n).mean(0).astype('f4')*120000-200
star=maximum_filter((R('2_denoised')-R('3_starless'))>1.5,13)
H,W=star.shape; bin=lambda a:a[:H//4*4,:W//4*4].reshape(H//4,4,W//4,4).mean((1,3))
ok=bin((~star).astype('f4')); a,b=[bin(np.where(star,0,g(x))) for x in (A,B)]
reg={'around NGC 1999':(2500,1500,3700,2700),'left':(300,1300,2300,3500),'lower right':(4200,2400,6000,3900),'below Orion':(1500,900,4800,1500)}
for s1,s2 in ((4,10),(10,25),(25,60),(60,150)):
    def band(x):
        f=lambda s:gaussian_filter(x,s/4)/np.maximum(gaussian_filter(ok,s/4),.05)
        return f(s1)-f(s2)
    p,q=band(a),band(b)
    for n,(x0,y0,x1,y1) in reg.items():
        c=np.s_[y0//4:y1//4,x0//4:x1//4]; k=ok[c]>.5; u,v=p[c][k],q[c][k]; l=np.percentile(abs(u-np.median(u)),98),np.percentile(abs(v-np.median(v)),98); j=(abs(u-np.median(u))<l[0])&(abs(v-np.median(v))<l[1]); u,v=u[j],v[j]
        r=np.corrcoef(u,v)[0,1]
        # chance level: same comparison with night 2 shifted well away
        sh=[]
        for dx,dy in ((90,0),(-90,0),(0,90),(0,-90),(70,70)):
            vv=np.roll(q,(dy,dx),(0,1))[c][k][j]; sh.append(np.corrcoef(u,vv)[0,1])
        cov=np.cov(u,v)[0,1]
        print('patch size %3d-%3d pixels  %-16s night-to-night correlation %.2f (shifted: %.2f rms)  size night1 %.3f night2 %.3f  common %.3f counts'%(s1,s2,n,r,np.std(sh),u.std(),v.std(),max(cov,0)**.5))
