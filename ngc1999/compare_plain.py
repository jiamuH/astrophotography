"""Side-by-side pictures without / with RC-Astro, and the blur-back test: (best small blur of the processed image) minus plain stack, relative to the noise."""
import numpy as np; from astropy.io import fits; from astropy.wcs import WCS; from scipy.ndimage import gaussian_filter,maximum_filter; from PIL import Image
R=lambda n:fits.getdata('rcastro/%s.fits'%n).mean(0).astype('f8')*120000-200; raw,den,less=R('0_linear'),R('2_denoised'),R('3_starless'); star=maximum_filter((den-less)>4,15); w=WCS(fits.getheader('ngc1999_stack.fits'),naxis=2)
q=lambda a,b:[int(v)-40+o for v,o in zip(w.all_world2pix(a,b,0),(5,0))]
n0=q(84.106,-6.712); reg={'Orion Nebula':(3300,180,420,160),'NGC 1999':(*n0,30,30),'HH 1 and HH 2':(n0[0]+40,n0[1]+95,45,55),'[B77] 120':(3010,1600,90,90),'IC 430':(2445,2790,60,60),'IC 421':(5386,3652,80,80),'faint dust, left':(900,2200,400,300),'faint dust, centre':(3100,1850,250,130)}
K=5
import sys
for n,(x,y,hw,hh) in (reg.items() if 'test' in sys.argv else ()):
    y0,y1,x0,x1=max(y-hh,K),y+hh,x-hw,x+hw; m=~star[y0:y1,x0:x1]; T=raw[y0:y1,x0:x1]
    if n=='NGC 1999': m[:]=True
    if n=='Orion Nebula': m&=T<3000
    A=np.stack([den[y0+i:y1+i,x0+j:x1+j][m] for i in range(-K,K+1) for j in range(-K,K+1)]+[np.ones(m.sum())],-1)
    # fit the blur on the left/right checkerboard half, judge on the other half
    yy,xx=np.mgrid[y0:y1,x0:x1]; h=(((yy//12+xx//12)%2)==0)[m]; c=np.linalg.lstsq(A[h],T[m][h],rcond=None)[0]; e=np.zeros(T.shape); e[m]=T[m]-A@c
    d=np.zeros(T.shape); d[m]=(T-den[y0:y1,x0:x1])[m]; nz=1.4826*np.median(abs((raw-gaussian_filter(raw,0)if 0 else raw[y0:y1,x0+3:x1+3]-raw[y0:y1,x0:x1])[m]))/2**.5 if n.startswith('faint') else None
    ph=np.sqrt(.11**2+np.median(T[m].clip(0))/.768/446*.45); g=lambda a:gaussian_filter(a,2)[m][~h]
    sig=gaussian_filter(den[y0:y1,x0:x1],2)[m]; print('%-20s typical signal %.2f  structure %.3f  |  difference before blurring back %.3f, after %.3f  (about %.1f%% of structure)'%(n,np.median(T[m]),1.4826*np.median(abs(sig-np.median(sig))),np.std(g(d)),np.std(g(e)),100*np.std(g(e))/np.std(sig)))
A,B=[Image.open('plots/ngc1999%s_full.png'%t) for t in ('_plain','')]; print(A.size,B.size)
for n,(x,y,hw,hh) in {'ngc1999':(n0[0]+10,n0[1]+40,180,240),'orion':(3300,400,450,400)}.items():
    s=1000/(2*hw)*1.0; box=(x-hw,y-hh,x+hw,y+hh); sz=(1000,int(2*hh*s)); C=Image.new('RGB',(2020,sz[1]),'white'); C.paste(A.crop(box).resize(sz,3),(0,0)); C.paste(B.crop(box).resize(sz,3),(1020,0)); C.save('plots/compare_%s_plain_left_rcastro_right.png'%n)
