import os, sys, json, time, numpy as np
from natn_model import simulate
PSI=[0.0,0.3,0.6,1.0]
os.makedirs('results', exist_ok=True)
def fin(o,k=20): return o[-k:].mean(0)
def e1():   # steady state vs eta at E=0.7
    etas=[0,.01,.02,.03,.04,.05,.06]; R=np.zeros((len(PSI),len(etas),30,4))
    for a,ps in enumerate(PSI):
        for b,e in enumerate(etas):
            for s in range(30):
                f=fin(simulate(Efun=lambda t:.7,eta=e,T=600,seed=s,psi=ps)); R[a,b,s]=[f[0],f[1],f[2],f[6]]
    json.dump(dict(psi=PSI,etas=etas,R=R.tolist()),open('results/psi1.json','w'))
def e3():   # persistence at E=0.5 after acute 0.9
    etas=[.02,.03,.04]; res={}
    for ps in PSI:
        for e in etas:
            ac=[];ct=[];hh=[]
            for s in range(30):
                o1=simulate(Efun=lambda t:.9 if t<200 else .5,eta=e,T=600,seed=s,psi=ps); o2=simulate(Efun=lambda t:.5,eta=e,T=600,seed=s,psi=ps)
                ac.append(fin(o1)[[0,6]].tolist()); ct.append(fin(o2)[[0,6]].tolist())
            res[f'{ps}_{e}']=dict(ac=ac,ct=ct)
    json.dump(res,open('results/psi3.json','w'))
def sweep(eta,L,seed,ps):
    up=np.round(np.arange(0,1.0001,.05),2); lv=list(up)+list(up[::-1][1:])
    o=simulate(Efun=lambda t:lv[min(t//L,len(lv)-1)],eta=eta,T=L*len(lv),seed=seed,psi=ps)
    end=np.array([o[(k+1)*L-1,0] for k in range(len(lv))]); Aup=end[:21]; Adn=np.concatenate([[end[20]],end[21:]])[::-1]
    return Aup.tolist(),Adn.tolist()
def e2():   # hysteresis
    etas=[.01,.02,.03,.04]; res={}
    for ps in PSI:
        for e in etas:
            U=[];D=[]
            for s in range(8):
                u,d=sweep(e,400,s,ps); U.append(u); D.append(d)
            res[f'{ps}_{e}']=dict(up=U,dn=D)
    json.dump(res,open('results/psi2.json','w'))
if __name__=='__main__':
    for n in sys.argv[1:]:
        t=time.time(); globals()[n](); print(n,'done',round(time.time()-t),'s',flush=True)
