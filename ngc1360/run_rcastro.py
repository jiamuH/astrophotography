"""Run BlurXTerminator, NoiseXTerminator and StarXTerminator on the unstretched stack -> files in rcastro/.
Options: --test (central 1024 pixels only), --sharpen-stars, --sharpen-nonstellar, --denoise"""
import argparse,subprocess,time,numpy as np; from astropy.io import fits
from stack_ngc1360 import plane
ap=argparse.ArgumentParser(); ap.add_argument('--test',action='store_true'); ap.add_argument('--sharpen-stars',default='0.35'); ap.add_argument('--sharpen-nonstellar',default='0.5'); ap.add_argument('--denoise',default='0.85'); o=ap.parse_args()
RC='/Applications/RC-Astro/CLI/rc-astro'; PED,FULL=500.,66000.; p='rcastro/'+('test_' if o.test else '')
im=fits.getdata('ngc1360_stack.fits').astype('f4'); m=14
im=np.stack([q-plane(q) for q in im])[:,m:-m,m:-m]          # flat sky, ragged edges removed
if o.test: H,W=im.shape[1:]; im=im[:,H//2-512:H//2+512,W//2-512:W//2+512]
fits.writeto(p+'0_linear.fits',((im+PED)/FULL).clip(0,1),overwrite=True)
def run(product,src,dst,*opt):
    t=time.time(); r=subprocess.run([RC,'--no-banner',product,p+src,'-o',p+dst,'--overwrite',*opt],capture_output=True,text=True); print(product,'exit',r.returncode,'%.0f s'%(time.time()-t),(r.stdout+r.stderr)[-350:] if r.returncode or o.test else '',flush=True); r.check_returncode()
run('bxt','0_linear.fits','1_sharp.fits','--sharpen-stars',o.sharpen_stars,'--sharpen-nonstellar',o.sharpen_nonstellar)
run('nxt','1_sharp.fits','2_denoised.fits','--denoise',o.denoise)
run('sxt','2_denoised.fits','3_starless.fits')
for n in ('0_linear','1_sharp','2_denoised','3_starless'):
    d=fits.getdata(p+n+'.fits')*FULL-PED; print('%-11s'%n,d.shape,'median',np.round(np.median(d,(1,2)),2),'noise',np.round([1.4826*np.median(abs(q-np.median(q))) for q in d],2),'max',d.max((1,2)).round())
