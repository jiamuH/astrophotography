"""Compare every file on a card with the same relative path in a copy: size, then 1 MB at N evenly spaced points. Reads only.
Usage: python3 check_photos_quick.py CARD_FOLDER COPY_FOLDER [POINTS, default 3]"""
import os,sys,time,fcntl
M=1<<20; A,B=sys.argv[1:3]; N=int(sys.argv[3]) if len(sys.argv)>3 else 3
def blocks(p,s):
    with open(p,'rb',buffering=0) as f:
        fcntl.fcntl(f,48,1)  # 48 = F_NOCACHE on macOS: do not keep the data in memory
        out=[]
        for k in range(N):
            f.seek(max(0,(s-M)*k//(N-1))); out.append(f.read(M))
    return out
t=time.time(); good=0; bad=[]; n=0
for r,d,fs in os.walk(A):
    for x in sorted(fs):
        if x.startswith('.'): continue
        n+=1; a=os.path.join(r,x); b=os.path.join(B,os.path.relpath(a,A)); s=os.path.getsize(a)
        if not os.path.exists(b): bad.append('missing '+b)
        elif os.path.getsize(b)!=s: bad.append('wrong size '+b)
        elif blocks(a,s)!=blocks(b,s): bad.append('different contents '+b)
        else: good+=1
print('files',n,'matching',good,'problems',len(bad),'seconds',round(time.time()-t)); print('\n'.join(bad[:30]))
