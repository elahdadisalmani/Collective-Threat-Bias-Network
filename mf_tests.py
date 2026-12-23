"""Agent-based tests of two predictions of the mean-field analysis (E10)."""
import json, numpy as np
from natn_model import simulate
fin = lambda o, k=20: o[-k:].mean(0)
res = {}
# (1) fixed points depend on eta/delta only: scaled pairs with the same ratio 0.75, E = 0.72 (inside the bistable window)
t1 = {}
for e, d in [(.015, .02), (.03, .04), (.06, .08)]:
    lo = [fin(simulate(Efun=lambda t: .72, eta=e, delta=d, T=1500, seed=s))[0] for s in range(20)]
    hi = [fin(simulate(Efun=lambda t: .72, eta=e, delta=d, T=1500, seed=s, init=(.9, .9)))[0] for s in range(20)]
    t1[f'{e}_{d}'] = dict(lo=lo, hi=hi)
res['scaling'] = t1
# (2) persistence with static weights should appear at a higher residual E than with adaptive weights
t2 = {}
for ad in (True, False):
    for Er in (.5, .6, .65):
        ac = [fin(simulate(Efun=lambda t: .9 if t < 200 else Er, eta=.04, T=600, seed=s, adapt_net=ad))[0] for s in range(30)]
        ct = [fin(simulate(Efun=lambda t: Er, eta=.04, T=600, seed=s, adapt_net=ad))[0] for s in range(30)]
        t2[f'{ad}_{Er}'] = dict(ac=ac, ct=ct)
res['static_persistence'] = t2
ms = lambda x: f"{np.mean(x):.3f} ± {np.std(x):.3f}"
for k, v in t1.items(): print('eta_delta', k, 'low-start', ms(v['lo']), 'high-start', ms(v['hi']))
for k, v in t2.items(): print('adaptive_Eresidual', k, 'acute', ms(v['ac']), 'control', ms(v['ct']))

# (3) ablated models: persistence at residual threat levels inside the shifted mean-field windows
cases = {'rho=0 (E_res=0.72)': (dict(rho=0.), .72, .9), 'lambda=0 (E_res=0.60)': (dict(lam=0.), .60, .9),
         'beta=0 (E_res=0.805, acute 1.0)': (dict(beta=0.), .805, 1.0), 'eta=0 (E_res=0.72)': (dict(eta=0.), .72, .9)}
t3 = {}
for k, (kw, Er, Ea) in cases.items():
    eta = kw.get('eta', .04); other = {a: b for a, b in kw.items() if a != 'eta'}
    ac = [fin(simulate(Efun=lambda t: Ea if t < 200 else Er, eta=eta, T=600, seed=s, **other))[0] for s in range(30)]
    ct = [fin(simulate(Efun=lambda t: Er, eta=eta, T=600, seed=s, **other))[0] for s in range(30)]
    t3[k] = dict(ac=ac, ct=ct); print(f'{k:34s} acute {ms(ac)} control {ms(ct)}')
res['ablation_shift'] = t3
json.dump(res, open('results/mf_tests.json', 'w'))
