"""Movie of the quasar close-up as the 14 frames are added one by one (fixed brightness stretch)."""
import contextlib, io, os, shutil, subprocess, tempfile, numpy as np, matplotlib.pyplot as plt
with contextlib.redirect_stdout(io.StringIO()): import measure_stack as m
SECONDS,HOLD=0.6,1.0         # time per step, and time on the final image
sd=np.array([1.4826*np.median(abs(c-np.median(c))) for c in m.full]); ref=np.median(m.full,(1,2)); qx,qy=m.qx,m.qy
tmp=tempfile.mkdtemp(); N=len(m.cube); lines=[]
for n in range(1,N+1):
    im=m.combine(np.arange(n)); F,s,_,_=m.analyse(im.mean(0)); sn=F[m.Q]/s
    rgb=(np.arcsinh(((im-ref[:,None,None])/sd[:,None,None]+2).clip(0)/4)/np.arcsinh(14)).clip(0,1)
    fig=plt.figure(figsize=(9,9)); ax=fig.add_axes([0,0,1,1]); ax.imshow(np.moveaxis(rgb,0,-1),interpolation='none'); ax.axis('off')
    ax.plot([qx+4,qx+10],[qy,qy],'r',lw=2.5); ax.plot([qx,qx],[qy+4,qy+10],'r',lw=2.5); ax.text(qx+11,qy,r'$\rm J0341{+}1720$',color='red',va='center')
    box=dict(fc='k',ec='none',alpha=.65,pad=5)
    ax.text(.035,.96,r'$\rm %d~frame%s,~%d~min$'%(n,'' if n==1 else 's',5*n),transform=ax.transAxes,color='w',va='top',bbox=box)
    ax.text(.965,.96,r'$\rm S/N=%.1f$'%sn,transform=ax.transAxes,color='w',va='top',ha='right',bbox=box)
    ax.set_xlim(qx-45,qx+45); ax.set_ylim(qy+45,qy-45); p='%s/%02d.png'%(tmp,n); fig.savefig(p,dpi=120); plt.close(fig)
    lines.append("file '%s'\nduration %.2f\n"%(p,HOLD if n==N else SECONDS))
open(tmp+'/list.txt','w').write(''.join(lines))
src=['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',tmp+'/list.txt']
subprocess.run(src+['-vf','fps=30,format=yuv420p','-c:v','libx264','-crf','14','-movflags','+faststart','plots/quasar_stack_movie.mp4'],check=True)
from PIL import Image
g=[Image.open('%s/%02d.png'%(tmp,n)).convert('RGB').resize((810,810),Image.LANCZOS).quantize(256) for n in range(1,N+1)]
g[0].save('plots/quasar_stack_movie.gif',save_all=True,append_images=g[1:],duration=[int(1e3*SECONDS)]*(N-1)+[int(1e3*HOLD)],loop=0)
shutil.rmtree(tmp)
