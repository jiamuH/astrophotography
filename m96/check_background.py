"""How flat is the background? Block medians (64 px) of the finished picture and of the starless linear image, shown with a strong stretch
-> scratch PNG, and the spread of the block levels. Usage: python3 check_background.py [picture.png] [starless.fits]"""
import sys,numpy as np; from PIL import Image; from astropy.io import fits
S='/private/tmp/claude-501/s/512256174912/scratchpad/'; png=sys.argv[1] if len(sys.argv)>1 else 'plots/m96_rcastro.png'; less=sys.argv[2] if len(sys.argv)>2 else 'rcastro/3_starless.fits'
def blk(a,n=64): h,w=a.shape[0]//n,a.shape[1]//n; return np.median(a[:h*n,:w*n].reshape(h,n,w,n).transpose(0,2,1,3).reshape(h,w,-1),2)
P=np.asarray(Image.open(png)).astype('f4').mean(2); b=blk(P); m=np.median(b)
L=fits.getdata(less).astype('f4').mean(0)*1e5-300; l=blk(L); ml=np.median(l)
print('finished picture, block levels (0-255): median %.1f, 2%%/98%% %.1f %.1f; corners %.1f %.1f %.1f %.1f'%(m,*np.percentile(b,[2,98]),b[0,0],b[0,-1],b[-1,0],b[-1,-1]))
print('starless linear, block levels [counts]: median %.1f, 2%%/98%% %.1f %.1f; corners %.1f %.1f %.1f %.1f'%(ml,*np.percentile(l,[2,98]),l[0,0],l[0,-1],l[-1,0],l[-1,-1]))
v=((b-m)/6*127+128).clip(0,255).astype('u1'); Image.fromarray(v).resize((b.shape[1]*8,b.shape[0]*8),Image.NEAREST).save(S+'bg_picture.png')
v=((l-ml)/max(abs(np.percentile(l-ml,[2,98])).max(),1e-3)*127+128).clip(0,255).astype('u1'); Image.fromarray(v).resize((l.shape[1]*8,l.shape[0]*8),Image.NEAREST).save(S+'bg_starless.png')
