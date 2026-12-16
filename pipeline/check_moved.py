"""Check that the functions moved into pipeline/core.py give the same results as the old copies.
Usage: python3 pipeline/check_moved.py OLD_FOLDER (saves old.npz)   then   python3 pipeline/check_moved.py (compares against the current modules)."""
import sys,os,glob,numpy as np; from astropy.io import fits
B='/Volumes/Jiamu12/asiair_data/'; F=sorted(glob.glob(B+'Jan_17_2026/M 96/Light*.fit'))[:2]; out='/private/tmp/claude-501/s/512256174912/scratchpad/old.npz'
here=os.path.dirname(os.path.abspath(__file__))
if len(sys.argv)>1: sys.path.insert(0,sys.argv[1]); os.chdir(here+'/../ngc1360')
else: sys.path[:0]=[here+'/../ngc1999',here+'/../ngc1360',here+'/../neptune_stack',here+'/../quasar_photo']; os.chdir(here+'/../ngc1360')
from xisf_reader import read_xisf; from stack_neptune import debayer,detect; from stack_ngc1360 import master,align; from stack_ngc1999 import blocks,smooth
dark,flat,bad=master(B+'Calibration_data/Flat/masterflat_rgb_dec17_25.xisf')
C=[debayer((fits.getdata(f).astype('f4')-dark)/flat) for f in F]; low=lambda c:c-np.median(c); S=[detect(low(c[1]),400) for c in C]
al,p,n,r,fl=align(C[1],S[0],S[1]); b=blocks(al[1]); sm=smooth(b,al[1].shape)
R=dict(xisf=read_xisf(B+'Calibration_data/Bias/Masterbias_gain100.xisf')[0][0][::97,::97],flat=flat[::7,::7],bad=bad,c=C[0][:,::7,::7],s0=S[0],s1=S[1],al=al[:,::7,::7],p=p,n=n,r=r,fl=fl,b=b,sm=sm[::7,::7])
if len(sys.argv)>1: np.savez(out,**R); print('old results saved')
else:
    O=np.load(out)
    for k,v in R.items(): print('%-5s identical: %s'%(k,np.array_equal(np.asarray(v),O[k],equal_nan=True) if np.asarray(v).dtype.kind=='f' else np.array_equal(v,O[k])))
