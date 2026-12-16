"""Quick look at a stack: whole frame (binned, strongly stretched) and the centre at full size. Usage: python3 look.py stack.fits name"""
import sys,numpy as np; from astropy.io import fits; from PIL import Image
d=fits.getdata(sys.argv[1]).astype('f4'); n=sys.argv[2]; print(d.shape)
d-=np.nanmedian(d,(1,2))[:,None,None]; s=1.4826*np.nanmedian(abs(d[1]-np.nanmedian(d[1]))); print('spread per channel',[round(float(1.4826*np.nanmedian(abs(q))),2) for q in d])
f=lambda q,s:(np.arcsinh((np.nan_to_num(q)+2*s)/(4*s)).clip(0)/np.arcsinh(60)).clip(0,1)
H,W=d.shape[1]//4,d.shape[2]//4; b=np.nanmean(d[:,:H*4,:W*4].reshape(3,H,4,W,4),(2,4)); b-=np.nanmedian(b,(1,2))[:,None,None]
Image.fromarray((np.moveaxis(f(b,s/2),0,-1)*255).astype('u1')).save('ic2423/plots/%s_whole.png'%n); y,x=d.shape[1]//2,d.shape[2]//2; Image.fromarray((np.moveaxis(f(d[:,y-600:y+600,x-800:x+800],s),0,-1)*255).astype('u1')).save('ic2423/plots/%s_centre.png'%n)
