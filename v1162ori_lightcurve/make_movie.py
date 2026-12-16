"""Movie of V1162 Ori and the stars around it with the light curve below -> plots/v1162ori_movie.mp4 and .gif
Each image is a running average of WINDOW frames, stepped by GROUP frames; sharpness is matched between images. Brightness scale is fixed. --image-only drops the light curve."""
import argparse,subprocess,tempfile,shutil,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter,shift
p=argparse.ArgumentParser(); p.add_argument('--group',type=int,default=3); p.add_argument('--window',type=int,default=21); p.add_argument('--fps',type=int,default=15); p.add_argument('--still',type=int,default=-1); p.add_argument('--amplify',type=float,default=1,help='multiply every pixel change from its time average by this factor'); p.add_argument('--image-only',action='store_true'); o=p.parse_args()
d=np.load('cutouts.npz'); n=len(d['cut'])//o.group; H=d['cut'].shape[-1]//2; hw=145; hh=75
C=[]; T=[]; V=[]
target=max(2.8,np.percentile(d['width'],90))                                     # common width, binned pixels
SM=np.array([gaussian_filter(c,(0,)+(np.sqrt(max(target**2-w**2,0))/2.355,)*2) for c,w in zip(d['cut'],d['width'])])
for j in range(n):
    m_=j*o.group+o.group//2; h_=min(o.window//2,m_,len(SM)-1-m_); h_=max(h_,o.window//4); s=slice(max(m_-h_,0),m_+h_+1)   # shorter window at both ends
    C.append(SM[s].mean(0)); T.append(d['hours'][s].mean()); V.append(d['V'][s].mean())
C=np.array(C); yy,xx=np.mgrid[-5:6,-5:6]
def centre(q): c=(q[H-5:H+6,H-5:H+6]-np.median(q[H-16:H+17,H-16:H+17])).clip(0); return np.array([(c*yy).sum(),(c*xx).sum()])/c.sum()
for c in C:                                # put blue and red on top of green (colour-pixel offset and atmospheric refraction)
    for ch in (0,2): c[ch]=shift(c[ch],centre(c[1])-centre(c[ch]),order=3,mode='nearest')
C=C[:,:,H-hh:H+hh+1,H-hw:H+hw+1]; T=np.array(T); V=np.array(V)
Y,X=np.mgrid[-hh:hh+1,-hw:hw+1]; a=(np.hypot(X,Y)<6); f=C[:,1][:,a].sum(1); bg=np.array([np.median(c[1][(np.hypot(X,Y)>10)&(np.hypot(X,Y)<15)]) for c in C]); f=-2.5*np.log10(f-bg*a.sum())
print('images %d; brightness measured on the movie images against the light curve: scatter %.4f mag, correlation %.3f'%(n,np.std(f-V),np.corrcoef(f,V)[0,1]))
wb=[C[:,c][:,a].sum(1).mean() for c in range(3)]; C=C*(wb[1]/np.array(wb))[None,:,None,None]; top=C[:,1][:,abs(Y)+abs(X)<2].max()*1.03
if o.amplify!=1:       # same factor for every star, faded out where there is only sky; the light curve below stays real
    C-=np.median(C,(2,3),keepdims=True); mean=C.mean(0,keepdims=True); lm=mean.mean(1,keepdims=True).clip(0); g3=lambda q:gaussian_filter(q,(0,0,3,3)); ratio=g3(C.mean(1,keepdims=True))/np.maximum(g3(lm),1e-6)   # local brightness relative to average
    s0=1.4826*np.median(abs(C[0].mean(0)-np.median(C[0].mean(0)))); w0=np.clip((g3(lm)/s0-3)/12,0,1); C=mean*(1+o.amplify*(ratio-1)*w0).clip(.02)
    for q,i_ in enumerate((3016425247889950080,3016421988011993984,3016516610434284672)):
        x_,y_=d['offs'][list(d['ids']).index(i_)]; g_=np.hypot(X-x_,Y-y_)<4; v_=C[:,1][:,g_].sum(1); print(('V1162 Ori','steady star','V1643 Ori')[q],'shown brightness relative to mean: %.2f to %.2f'%(v_.min()/v_.mean(),v_.max()/v_.mean()))
    top=C[:,1][:,abs(Y)+abs(X)<2].max()*1.03
sky=np.median(C,(2,3),keepdims=True); C0=C-sky; sg=1.4826*np.median(abs(C0[:,1])); L=C0.mean(1,keepdims=True); L=np.maximum(L,0); soft=6*sg if o.amplify==1 else .02*top
gain=np.arcsinh(L/soft)/np.arcsinh(.9*top/soft)/np.maximum(L,1e-3); gain=np.where(L>sg*.5,gain,1/soft/np.arcsinh(.9*top/soft))   # stretch the luminance, keep the colour
cw=np.clip((gaussian_filter(L,(0,0,1,1))/sg-1)/4,0,1); C0=cw*C0+(1-cw)*C0.mean(1,keepdims=True)     # no colour where there is only noise
rgb=C0*gain+np.array([.035,.04,.055])[None,:,None,None]; over=rgb.max(1,keepdims=True); rgb=np.where(over>1,rgb/over+(1-rgb/over)*np.clip((over-1)*.8,0,1),rgb)
rgb=np.moveaxis(rgb.clip(0,1),1,-1)
plt.rcParams.update({'text.usetex':True,'axes.linewidth':2,'font.family':'serif','font.weight':'heavy','font.size':20}); plt.rcParams['text.latex.preamble']=r'\usepackage{amsmath} \usepackage{bm} \boldmath'
W=10.; ih=W*(2*hh+1)/(2*hw+1); fh=ih if o.image_only else ih+4; fig=plt.figure(figsize=(W,round(fh*50)/50)); ax=fig.add_axes([0,1-ih/fh,1,ih/fh]); ax.axis('off')
im=ax.imshow(rgb[0],extent=(-hw-.5,hw+.5,hh+.5,-hh-.5),interpolation='bicubic',aspect='auto')
def tag(x,y,s,c): ax.plot([x+6,x+12],[y,y],color=c,lw=2); ax.plot([x,x],[y+6,y+12],color=c,lw=2); ax.text(x+13,y,s,color=c,va='center',fontsize=17)
tag(0,0,r'$\rm V1162~Ori$','#ff7070'); i=list(d['ids']).index(3016516610434284672); ox,oy=d['offs'][i]; tag(ox,oy,r'$\rm V1643~Ori$','#8fd0ff') if abs(ox)<hw-3 else None
# enlarged views: V1162 Ori and a steady star of similar brightness, same scale
zoom=[]
for q,(nm,(zx,zy),cl) in enumerate((('V1162~Ori',(0,0),'#ff7070'),('Steady~star',d['offs'][list(d['ids']).index(3016421988011993984)],'w'))):
    r0,c0=int(round(zy))+hh,int(round(zx))+hw; w_=.19; e=fig.add_axes([.585+q*.205,1-(.02*W+w_*W)/fh,w_,w_*W/fh]); e.set_xticks([]); e.set_yticks([])
    for sp in e.spines.values(): sp.set_color(cl)
    sc_=C[:,1,r0-2:r0+3,c0-2:c0+3].max(); sc_=np.percentile(C[:,1,r0-1:r0+2,c0-1:c0+2].max((1,2)),98); st=C[:,1,r0-4:r0+5,c0-4:c0+5]/sc_
    zoom.append((e.imshow(st[0],cmap='inferno',vmin=.35 if o.amplify==1 else .05,vmax=.88,interpolation='bicubic'),st)); e.text(.5,.03,r'$\rm %s$'%nm,transform=e.transAxes,color=cl,ha='center',va='bottom',fontsize=14)
if o.amplify!=1: ax.text(.02,.04,r'$\rm Brightness~changes~amplified~%g\times$'%o.amplify,transform=ax.transAxes,color='#ffd040',va='bottom',fontsize=17)
t_=ax.text(.02,.95,'',transform=ax.transAxes,color='w',va='top'); sc=5*60/4.131; ax.plot([hw-8-sc,hw-8],[hh-7]*2,'w-',lw=2.5); ax.text(hw-8-sc/2,hh-10,r"$5~\rm arcmin$",color='w',ha='center',va='bottom',fontsize=15)
if not o.image_only:
    b=fig.add_axes([.125,.95/fh,.85,2.85/fh]); b.plot(d['fit_t'],d['fit_v'],color='0.6',lw=2); nb=len(d['V'])//5; hb,vb=[d[q_][:nb*5].reshape(nb,5) for q_ in ('hours','V')]   # separate 5-frame averages, standard error as error bar
    hb=hb.mean(1); eb=[b.errorbar([h_],[v_.mean()],yerr=[v_.std(ddof=1)/5**.5],fmt='o',color='C3',ms=5,capsize=3,elinewidth=1.5) for h_,v_ in zip(hb,vb)]; now=b.axvline(0,color='k',lw=2)
    b.set_xlim(0,T[-1]+.08); b.set_ylim(10.065,9.85); b.set_xlabel(r'$\rm Time~since~first~frame~[hours]$'); b.set_ylabel(r'$V~\rm [mag]$'); b.minorticks_on(); b.tick_params(which='both',direction='in',top=True,right=True); b.tick_params(which='major',length=8,width=1.5); b.tick_params(which='minor',length=4,width=1)
def draw(j):
    [a_.set_data(b_[j]) for a_,b_ in zoom]; im.set_data(rgb[j]); t_.set_text(r'$\rm %.2f~hours$'%T[j])
    if not o.image_only: now.set_xdata([T[j]]*2); [a_.set_visible(h_<=T[j]+.02) for h_,e_ in zip(hb,eb) for a_ in (e_[0],*e_[1],*e_[2])]
name='v1162ori_movie'+('_amplified' if o.amplify!=1 else '')+('_image_only' if o.image_only else '')
if o.still>=0: draw(o.still); fig.savefig('plots/movie_test_still_%d.png'%o.still,dpi=100); raise SystemExit
tmp=tempfile.mkdtemp()
for j in range(n): draw(j); fig.savefig('%s/%03d.png'%(tmp,j),dpi=100)
src=['ffmpeg','-y','-loglevel','error','-framerate',str(o.fps),'-i',tmp+'/%03d.png']
subprocess.run(src+['-vf','scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p','-c:v','libx264','-crf','14','-movflags','+faststart','plots/%s.mp4'%name],check=True)
subprocess.run(src+['-vf','scale=800:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse','-loop','0','plots/%s.gif'%name],check=True); shutil.rmtree(tmp); print('saved',name)
