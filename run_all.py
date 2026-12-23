"""Reproduces all numerical experiments of the revised NATN manuscript.
Usage: python run_all.py <exp>   with <exp> in {exp1,...,exp8}"""
import os, sys, json, time
import numpy as np, networkx as nx
from natn_model import simulate
trapz = getattr(np, 'trapezoid', None) or np.trapz   # numpy >= 2 renamed trapz to trapezoid

def fin(o, k=20):           # time-average of the last k steps
    return o[-k:].mean(0)

def save(name, d):
    os.makedirs('results', exist_ok=True)
    json.dump(d, open(f'results/{name}.json', 'w'))

def lcc(a, mask):
    if mask.sum() == 0: return 0.0
    G = nx.from_numpy_array(((a + a.T) > 0).astype(int)); H = G.subgraph(np.where(mask)[0])
    return max((len(c) for c in nx.connected_components(H)), default=0) / len(mask)

NS = 30
def exp1():
    etas = [0, .01, .02, .03, .04, .05, .06]; H0s = [.2, .35, .5, .65, .8]
    R = np.zeros((len(etas), len(H0s), NS, 5))
    for i, e in enumerate(etas):
        for j, h in enumerate(H0s):
            for s in range(NS):
                o = simulate(Efun=lambda t: .7, eta=e, H0=h, T=600, seed=s)
                f = fin(o); R[i, j, s] = [f[0], f[1], f[2], f[3], f[4]]
    save('exp1', dict(etas=etas, H0s=H0s, R=R.tolist()))

def sweep(eta, L, seed, **kw):
    up = np.round(np.arange(0, 1.0001, .05), 2); dn = up[::-1][1:]
    levels = list(up) + list(dn)
    o = simulate(Efun=lambda t: levels[min(t // L, len(levels) - 1)], eta=eta, T=L * len(levels), seed=seed, **kw)
    endA = np.array([o[(k + 1) * L - 1, 0] for k in range(len(levels))])
    Aup = endA[:21]; Adn = np.concatenate([[endA[20]], endA[21:]])   # E=1.0, .95, ..., 0
    return Aup, Adn[::-1]                                          # both indexed by E=0..1

def area(Aup, Adn):
    E = np.linspace(0, 1, 21); return trapz(Adn - Aup, E)

def exp2():
    etas = [0, .01, .02, .03, .04, .05, .06]; NSW = 10
    loops = {}
    for e in etas:
        U = []; D = []
        for s in range(NSW):
            u, d = sweep(e, 400, s); U.append(u); D.append(d)
        loops[str(e)] = dict(up=np.array(U).tolist(), dn=np.array(D).tolist())
    Ldep = {}
    for L in [25, 100, 400, 1600]:
        ar = []
        for s in range(6):
            u, d = sweep(.04, L, s); ar.append(area(u, d))
        Ldep[str(L)] = ar
    # long-run initial-condition test (true bistability)
    ic = {}
    for E in [.6]:
        lo = [simulate(Efun=lambda t: E, eta=.04, T=3000, seed=s)[-1, 0] for s in range(20)]
        hi = [simulate(Efun=lambda t: E, eta=.04, T=3000, seed=s, init=(.9, .9))[-1, 0] for s in range(20)]
        ic[str(E)] = dict(lo=lo, hi=hi)
    save('exp2', dict(etas=etas, loops=loops, Ldep=Ldep, ic=ic))

def exp3():
    etas = [.01, .02, .03, .04, .05, .06]
    res = {}
    for e in etas:
        ac = []; ct = []; tau = []; peak = []; acs = []; cts = []
        for s in range(NS):
            o1 = simulate(Efun=lambda t: .9 if t < 200 else .5, eta=e, T=600, seed=s)
            o2 = simulate(Efun=lambda t: .5, eta=e, T=600, seed=s)
            ac.append(fin(o1)[:2].tolist()); ct.append(fin(o2)[:2].tolist())
            ref = simulate(Efun=lambda t: 0., eta=e, T=300, seed=s)[-1, 0]
            o3 = simulate(Efun=lambda t: .9 if t < 200 else 0., eta=e, T=1200, seed=s)
            post = o3[200:, 0]; idx = np.where(post <= ref + .02)[0]
            tau.append(int(idx[0]) if len(idx) else 1000); peak.append(float(o3[199, 0]))
            if e in (.01, .04): acs.append(o1[:, 0].tolist()); cts.append(o2[:, 0].tolist())
        res[str(e)] = dict(ac=ac, ct=ct, tau=tau, peak=peak, acs=acs, cts=cts)
    save('exp3', res)

def exp4():
    res = {}
    for e in [.03, .04]:
        for topo in ['er', 'ws', 'ba']:
            for ad in [True, False]:
                r = []
                for s in range(NS):
                    o = simulate(Efun=lambda t: .7, eta=e, T=600, topo=topo, adapt_net=ad, seed=s)
                    r.append(fin(o)[[0, 1, 2, 3]].tolist())
                res[f'{e}_{topo}_{ad}'] = r
    save('exp4', res)

def exp5():
    res = {}
    for beta in [.5, 1, 2, 3, 4]:
        for e in [.01, .02, .04]:
            for topo in ['er', 'ba']:
                r = []
                for s in range(NS):
                    o, st = simulate(Efun=lambda t: 1., eta=e, beta=beta, T=800, topo=topo, seed=s, frac_exposed=.3, return_state=True)
                    un = st['s'] == 0
                    r.append([(st['A'][un] >= .5).mean(), st['A'][un].mean(), lcc(st['a'], st['A'] >= .5)])
                res[f'beta{beta}_eta{e}_{topo}'] = r
    fs = {}
    for f in [.05, .1, .2, .3, .4, .5]:
        for e in [.02, .04]:
            r = []
            for s in range(NS):
                o, st = simulate(Efun=lambda t: 1., eta=e, beta=4., T=800, topo='er', seed=s, frac_exposed=f, return_state=True)
                un = st['s'] == 0; r.append((st['A'][un] >= .5).mean())
            fs[f'{f}_{e}'] = r
    tg = {}
    for ex in ['random', 'hubs']:
        r = []
        for s in range(NS):
            o, st = simulate(Efun=lambda t: 1., eta=.04, beta=4., T=800, topo='ba', seed=s, frac_exposed=.1, expose=ex, return_state=True)
            un = st['s'] == 0; r.append((st['A'][un] >= .5).mean())
        tg[ex] = r
    res['fsweep'] = fs; res['targeting'] = tg
    save('exp5', res)

def exp6():
    conds = {'Full model': {}, 'Static network ($\\mu=\\nu=0$)': dict(adapt_net=False), 'No bias accumulation ($\\eta=0$)': dict(eta=0.),
             'No sensitization ($\\rho=0$)': dict(rho=0.), 'No regulation loss ($\\lambda=0$)': dict(lam=0.), 'No social input ($\\beta=0$)': dict(beta=0.)}
    res = {}
    for name, kw in conds.items():
        kk = dict(eta=.04); kk.update(kw)
        hi = []; ac = []; ct = []
        for s in range(NS):
            hi.append(fin(simulate(Efun=lambda t: .7, T=600, seed=s, **kk))[:2].tolist())
            ac.append(fin(simulate(Efun=lambda t: .9 if t < 200 else .5, T=600, seed=s, **kk))[0])
            ct.append(fin(simulate(Efun=lambda t: .5, T=600, seed=s, **kk))[0])
        res[name] = dict(hi=hi, ac=ac, ct=ct)
    save('exp6', res)

def exp7():
    from scipy.stats import qmc
    names = ['eta', 'delta', 'gamma', 'rho', 'lam', 'alpha', 'beta', 'phi', 'omega', 'kappa', 'g', 'theta0', 'H0', 'mu', 'nu', 'zeta']
    base = dict(eta=.04, delta=.04, gamma=.25, rho=.3, lam=.6, alpha=.35, beta=.5, phi=.45, omega=.25, kappa=.5, g=8., theta0=.45, H0=.5, mu=2e-3, nu=1e-3, zeta=1e-2)
    lo = np.array([base[n] * .7 for n in names]); hi = np.array([base[n] * 1.3 for n in names])
    lo[0], hi[0] = .02, .06; lo[12], hi[12] = .2, .8
    X = qmc.scale(qmc.LatinHypercube(d=len(names), seed=1).random(400), lo, hi)
    Y = []
    for i, x in enumerate(X):
        o = simulate(Efun=lambda t: .7, T=600, seed=i, **dict(zip(names, x)))
        Y.append(fin(o)[:3].tolist())
    save('exp7', dict(names=names, X=X.tolist(), Y=Y))

def exp8():
    res = {}
    for N in [75, 150, 300, 600]:
        res[str(N)] = [fin(simulate(Efun=lambda t: .7, eta=.03, N=N, T=600, seed=s))[[0, 1, 2]].tolist() for s in range(20)]
    save('exp8', res)

if __name__ == '__main__':
    for n in sys.argv[1:]:
        t = time.time(); globals()[n](); print(n, 'done', round(time.time() - t), 's', flush=True)
