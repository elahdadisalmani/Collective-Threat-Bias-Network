"""Recomputes the numerical tables of the manuscript (Tables 2-5) and of the Supplementary Material (S1-S3)
from the stored simulation results (results/*.json). Output: tables/*.csv and tables/all_tables.md."""
import os, json, csv, numpy as np
from mean_field import P0, window
trapz = getattr(np, 'trapezoid', None) or np.trapz
os.makedirs('tables', exist_ok=True)
L = lambda n: json.load(open(f'results/{n}.json'))
ms = lambda x, n=3: f"{np.mean(x):.{n}f} ± {np.std(x):.{n}f}"
Es = np.linspace(0, 1, 21)
md = []
def emit(name, title, header, rows):
    with open(f'tables/{name}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    md.append(f'### {title}\n\n| ' + ' | '.join(header) + ' |\n|' + '---|' * len(header) + '\n' + '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in rows) + '\n')

def win(u, d, thr=0.1):
    gap = np.mean(d, 0) - np.mean(u, 0); w = Es[gap > thr]
    return f'{w[0]:.2f}-{w[-1]:.2f}' if len(w) else 'none'

e1, e2, e3, e4, e6, e8 = L('exp1'), L('exp2'), L('exp3'), L('exp4'), L('exp6'), L('exp8')
R = np.array(e1['R']); etas = e1['etas']; j5 = e1['H0s'].index(0.5)

# Table 2
rows = []
for i, e in enumerate(etas):
    lp = e2['loops'][str(e)]; u = np.array(lp['up']); d = np.array(lp['dn'])
    ar = [trapz(d[s] - u[s], Es) for s in range(len(u))]
    xi = np.max(np.diff(u.mean(0)) / 0.05)
    k = str(e)
    if k in e3:
        ac = np.array(e3[k]['ac'])[:, 0]; ct = np.array(e3[k]['ct'])[:, 0]; per = f'{ac.mean():.3f} / {ct.mean():.3f}'; tau = ms(e3[k]['tau'], 1)
    else:
        per, tau = '-', '-'
    rows.append([e, ms(R[i, j5, :, 0]), f'{R[i, j5, :, 2].mean():.3f}', ms(ar), f'{xi:.2f}', win(u, d), per, tau])
emit('Table2', 'Table 2. Summary by sensitization rate (H0 = 0.5)', ['eta', 'CTA (E=0.7)', 'Fc', 'loop area', 'Xi_N', 'bistable E window', 'CTA after acute / control (E=0.5)', 'tau_r'], rows)

# Table 5 (and mean-field windows)
rows = []
for e in (0.02, 0.03, 0.04, 0.05, 0.06):
    lp = e2['loops'].get(str(e)); abm = win(np.array(lp['up']), np.array(lp['dn'])) if lp else 'n/a'
    w1 = window(dict(P0, eta=e)); w2 = window(dict(P0, eta=e, adapt=False))
    f = lambda w: 'none' if w is None else (f'{w[0]:.2f}-{w[1]:.2f}' if w[1] - w[0] > 0.005 else f'single point near {w[0]:.2f}')
    rows.append([e, abm, f(w1), f(w2)])
emit('Table5', 'Table 5. Bistable range of E', ['eta', 'agent-based', 'mean field, adaptive links', 'mean field, static links'], rows)

# Table 3
mf = L('mf_tests'); sp = mf['static_persistence']; ab = mf['ablation_shift']
conds = [('Full model', {}, 'True_0.6', None), ('Static weights', dict(adapt=False), 'False_0.6', None),
         ('No bias accumulation (eta=0)', dict(eta=0.), None, 'eta=0 (E_res=0.72)'), ('No sensitivity adaptation (rho=0)', dict(rho=0.), None, 'rho=0 (E_res=0.72)'),
         ('No regulation loss (lambda=0)', dict(lam=0.), None, 'lambda=0 (E_res=0.60)'), ('No social input (beta=0)', dict(beta=0.), None, 'beta=0 (E_res=0.805, acute 1.0)')]
keys6 = list(e6.keys()); rows = []; Estar = {0: '0.60', 1: '0.60', 2: '0.72', 3: '0.72', 4: '0.60', 5: '0.805'}
for i, (nm, kw, k1, k2) in enumerate(conds):
    d6 = e6[keys6[i]]; gap = np.array(d6['ac']) - np.array(d6['ct'])
    pp = dict(P0, eta=.04); pp.update(kw); w = window(pp, np.linspace(0, 1.5, 601)); wtxt = 'none' if w is None else f'{w[0]:.3f}-{w[1]:.3f}'
    src = sp[k1] if k1 else ab[k2]
    rows.append([nm, ms(np.array(d6['hi'])[:, 0]), ms(gap), wtxt, Estar[i], f"{ms(src['ac'])} / {ms(src['ct'])}"])
emit('Table3', 'Table 3. Ablation at eta = 0.04', ['condition', 'CTA (E=0.7)', 'persistence gap (E=0.5)', 'mean-field bistable range', 'E*', 'CTA after acute / control at E*'], rows)

# Table 4 (erosion of homeostatic capacity)
p1, p2, p3 = L('psi1'), L('psi2'), L('psi3'); Rp = np.array(p1['R']); rows = []
for e in (0.02, 0.03, 0.04):
    for a, ps in enumerate(p1['psi']):
        b = p1['etas'].index(e); u = np.array(p2[f'{ps}_{e}']['up']); d = np.array(p2[f'{ps}_{e}']['dn'])
        ar = [trapz(d[s] - u[s], Es) for s in range(len(u))]
        ac = np.array(p3[f'{ps}_{e}']['ac'])[:, 0]; ct = np.array(p3[f'{ps}_{e}']['ct'])[:, 0]
        rows.append([e, ps, f'{Rp[a, b, :, 3].mean():.3f}', ms(Rp[a, b, :, 0]), ms(ar), win(u, d), f'{ac.mean():.3f} / {ct.mean():.3f}'])
emit('Table4', 'Table 4. Erosion of social homeostatic capacity', ['eta', 'psi', 'mean H (E=0.7)', 'CTA (E=0.7)', 'loop area', 'bistable E window', 'CTA after acute / control (E=0.5)'], rows)

# Supplementary tables
rows = [[e, ms(R[i, j5, :, 1]), f'{R[i, j5, :, 3].mean():.4f}', f'{R[i, j5, :, 4].mean():.4f}'] for i, e in enumerate(etas)]
emit('TableS1', 'Table S1. CTB and variances at E = 0.7 (H0 = 0.5)', ['eta', 'CTB', 'V_A', 'V_B'], rows)
rows = [[t.upper()] + [f"{ms(np.array(e4[f'0.04_{t}_{ad}'])[:, 0])} / {ms(np.array(e4[f'0.04_{t}_{ad}'])[:, 2])}" for ad in ('True', 'False')] for t in ('er', 'ws', 'ba')]
emit('TableS2', 'Table S2. Topology at eta = 0.04, E = 0.7 (CTA / Fc)', ['network', 'adaptive weights', 'static weights'], rows)
rows = [[N] + [ms(np.array(v)[:, k]) for k in range(3)] for N, v in e8.items()]
emit('TableS3', 'Table S3. Population size at eta = 0.03, E = 0.7', ['N', 'CTA', 'CTB', 'Fc'], rows)
open('tables/all_tables.md', 'w', encoding='utf-8').write('\n'.join(md))
print('tables written')
