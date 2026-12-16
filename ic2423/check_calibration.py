"""Where does the 0.09 mag zero point scatter come from, and which frames are dimmed?"""
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from plot_lightcurves import *
print('dimming per frame',np.round(loss-np.median(loss),3)[::6],'worst',np.argsort(-abs(loss-np.median(loss)))[:5],np.round(np.sort(loss-np.median(loss))[[0,1,-2,-1]],3))
P=np.nanmedian(z['pos'],0)
for nm,F in (('green',flux['green']),('all',flux['all'])):
    M=-2.5*np.log10(np.where(F>0,F,np.nan)); b=np.nanmedian(M,0)
    for lab,g in (('bright 9-12',use),('13-15 near centre',(G>13)&(G<15)&(var==0)&np.isfinite(b))):
        x,y=((P[g]-[1561,1044])/1561).T; c=col[g]; d=(V-b)[g]; ok=np.isfinite(d+x+y)
        A=np.column_stack([np.ones(len(d)),c,c**2,c**3]); B_=np.column_stack([A,x,y,x*x,y*y,x*y]); out=[]
        for Q in (A,B_):
            k=ok.copy()
            for _ in range(6): s=np.linalg.lstsq(Q[k],d[k],rcond=None)[0]; r=d-Q@s; k=ok&(abs(r)<3.5*1.4826*np.median(abs(r[k])))
            out.append(1.4826*np.median(abs(r[k])))
        print(nm,lab,'stars',g.sum(),'robust scatter with colour only %.3f, with colour and position %.3f; position terms'%tuple(out),np.round(s[4:],3))
