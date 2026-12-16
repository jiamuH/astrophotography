"""Photometry with dark and flat for both NGC 1999 nights, then all light-curve plots. Finished photometry is reused unless --redo is given."""
import os,sys,subprocess
def run(*a): print('\n>>',' '.join(a),flush=True); subprocess.run([sys.executable,'-W','ignore',*a],check=True)
for n in '21':
    if '--redo' in sys.argv or not os.path.exists('photometry_night%s.npz'%n): run('photometry.py','--night',n)
    run('lightcurve.py','--night',n); run('plot_variables.py','--night',n)
run('two_nights.py'); print('\nALL PLOTS DONE')
