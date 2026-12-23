import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 200, 'savefig.dpi': 600, 'savefig.bbox': 'tight'})

import os
from PIL import Image
FIGMAP = {1: 2, 2: 1, 3: 5, 4: 4, 5: 3, 6: 6, 7: 7}   # internal index -> number in the manuscript
def save(n):
    tmp = f'figs/_tmp{n}.png'; plt.savefig(tmp); plt.close()
    Image.open(tmp).convert('RGB').save(f'figs/Figure_{FIGMAP[n]}.tiff', dpi=(600, 600), compression='tiff_lzw'); os.remove(tmp)
trapz = getattr(np, 'trapezoid', None) or np.trapz   # numpy >= 2 renamed trapz to trapezoid
os.makedirs('figs', exist_ok=True)
L = lambda n: json.load(open(f'results/{n}.json'))
col = {0.2: '#d95f02', 0.5: '#1b9e77', 0.8: '#7570b3'}
def prcc(X, y):
    from scipy.stats import rankdata
    X = np.apply_along_axis(rankdata, 0, np.array(X)); y = rankdata(y); out = []
    for j in range(X.shape[1]):
        Z = np.delete(X, j, 1); Z = np.c_[np.ones(len(y)), Z]
        rx = X[:, j] - Z @ np.linalg.lstsq(Z, X[:, j], rcond=None)[0]; ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
        out.append(np.corrcoef(rx, ry)[0, 1])
    return np.array(out)

# ---- Fig 1
e1 = L('exp1'); e2 = L('exp2'); R = np.array(e1['R']); etas = e1['etas']; H0s = e1['H0s']
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3))
im = ax[0].imshow(R[:, :, :, 1].mean(2).T, origin='lower', aspect='auto', cmap='viridis', extent=[-.005, .065, .125, .875])
ax[0].set_xlabel(r'sensitization rate $\eta$'); ax[0].set_ylabel(r'homeostatic capacity $H_0$'); ax[0].set_title('(a) CTB at $E=0.7$ (low-activation start)')
plt.colorbar(im, ax=ax[0], fraction=.046)
Es = np.linspace(0, 1, 21); et = e2['etas']
W = np.array([np.mean(e2['loops'][str(e)]['dn'], 0) - np.mean(e2['loops'][str(e)]['up'], 0) for e in et])
im = ax[1].imshow(W, origin='lower', aspect='auto', cmap='magma', extent=[-.025, 1.025, -.005, .065], vmin=0)
ax[1].set_xlabel('environmental threat $E$'); ax[1].set_ylabel(r'$\eta$'); ax[1].set_title(r'(b) hysteresis gap $M_A^{\downarrow}-M_A^{\uparrow}$')
plt.colorbar(im, ax=ax[1], fraction=.046); plt.tight_layout(); save(1)

# ---- Fig 2
fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4))
for k, (idx, tt) in enumerate([(0, '(a) CTA'), (1, '(b) CTB'), (2, '(c) supra-threshold fraction $F_c$')]):
    for h in (0.2, 0.5, 0.8):
        j = H0s.index(h); m = R[:, j, :, idx].mean(1); s = R[:, j, :, idx].std(1)
        ax[k].errorbar(etas, m, s, marker='o', ms=3, lw=1, capsize=2, color=col[h], label=f'$H_0={h}$')
    ax[k].set_xlabel(r'$\eta$'); ax[k].set_title(tt, fontsize=8)
ax[0].legend(frameon=False, fontsize=7); plt.tight_layout(); save(2)

# ---- Fig 3 topology
e4 = L('exp4'); fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.4)); names = ['ER', 'WS', 'BA']
for k, (idx, tt) in enumerate([(0, '(a) CTA'), (1, '(b) CTB'), (2, '(c) $F_c$')]):
    for a_i, ad in enumerate([True, False]):
        m = [np.mean(np.array(e4[f'0.03_{t}_{ad}'])[:, idx]) for t in ['er', 'ws', 'ba']]
        s = [np.std(np.array(e4[f'0.03_{t}_{ad}'])[:, idx]) for t in ['er', 'ws', 'ba']]
        ax[k].bar(np.arange(3) + (a_i - .5) * .38, m, .38, yerr=s, capsize=2, label='adaptive $W$' if ad else 'static $W$', color=['#1b9e77', '#999999'][a_i])
    ax[k].set_xticks(range(3)); ax[k].set_xticklabels(names); ax[k].set_title(tt, fontsize=8)
ax[0].legend(frameon=False, fontsize=7); plt.tight_layout(); save(3)

# ---- Fig 4 persistence
e3 = L('exp3'); fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5))
for e, c in [('0.01', '#1b9e77'), ('0.04', '#d95f02')]:
    a = np.array(e3[e]['acs']); k = np.array(e3[e]['cts'])
    ax[0].plot(a.mean(0), color=c, lw=1.2, label=fr'acute$\to$residual, $\eta={e}$'); ax[0].fill_between(range(a.shape[1]), a.mean(0) - a.std(0), a.mean(0) + a.std(0), color=c, alpha=.2)
    ax[0].plot(k.mean(0), color=c, lw=1, ls='--', label=fr'control, $\eta={e}$')
ax[0].axvline(200, color='k', lw=.6, ls=':'); ax[0].set_xlabel('time step'); ax[0].set_ylabel('CTA'); ax[0].set_title('(a) $E$: 0.9 $\\to$ 0.5 at $t=200$', fontsize=8); ax[0].legend(frameon=False, fontsize=6)
ee = [float(x) for x in e3.keys()]
ma = [np.mean(np.array(e3[str(e)]['ac'])[:, 0]) for e in ee]; sa = [np.std(np.array(e3[str(e)]['ac'])[:, 0]) for e in ee]
mc = [np.mean(np.array(e3[str(e)]['ct'])[:, 0]) for e in ee]; sc = [np.std(np.array(e3[str(e)]['ct'])[:, 0]) for e in ee]
ax[1].errorbar(ee, ma, sa, marker='o', ms=3, capsize=2, color='#d95f02', label='after acute phase'); ax[1].errorbar(ee, mc, sc, marker='s', ms=3, capsize=2, color='#1b9e77', label='control')
ax[1].set_xlabel(r'$\eta$'); ax[1].set_ylabel('final CTA ($t=600$)'); ax[1].set_title('(b) persistence at $E=0.5$', fontsize=8); ax[1].legend(frameon=False, fontsize=7)
mt = [np.mean(e3[str(e)]['tau']) for e in ee]; st = [np.std(e3[str(e)]['tau']) for e in ee]
ax[2].errorbar(ee, mt, st, marker='o', ms=3, capsize=2, color='#7570b3'); ax[2].set_xlabel(r'$\eta$'); ax[2].set_ylabel(r'$\tau_r$ (steps)'); ax[2].set_title('(c) recovery time after $E\\to0$', fontsize=8)
plt.tight_layout(); save(4)

# ---- Fig 5 hysteresis
fig, ax = plt.subplots(2, 3, figsize=(7.4, 4.4)); ax = ax.ravel()
for k, e in enumerate(['0.01', '0.03', '0.04', '0.06']):
    u = np.array(e2['loops'][e]['up']); d = np.array(e2['loops'][e]['dn'])
    ax[k].errorbar(Es, u.mean(0), u.std(0), color='#1b9e77', marker='o', ms=2.5, lw=1, capsize=1.5, label=r'increasing $E$')
    ax[k].errorbar(Es, d.mean(0), d.std(0), color='#d95f02', marker='s', ms=2.5, lw=1, capsize=1.5, label=r'decreasing $E$')
    ax[k].set_title(fr'({"abcd"[k]}) $\eta={e}$', fontsize=8); ax[k].set_xlabel('$E$'); ax[k].set_ylabel('CTA'); ax[k].set_ylim(0, 1)
ax[0].legend(frameon=False, fontsize=6.5)
def area(u, d): return trapz(d - u, Es)
ar = [[area(np.array(e2['loops'][str(e)]['up'])[s], np.array(e2['loops'][str(e)]['dn'])[s]) for s in range(10)] for e in et]
ax[4].errorbar(et, np.mean(ar, 1), np.std(ar, 1), marker='o', ms=3, capsize=2, color='#7570b3'); ax[4].set_xlabel(r'$\eta$'); ax[4].set_ylabel('loop area'); ax[4].set_title('(e) loop area ($L=400$)', fontsize=8)
Ls = list(e2['Ldep'].keys()); ax[5].errorbar([int(x) for x in Ls], [np.mean(e2['Ldep'][x]) for x in Ls], [np.std(e2['Ldep'][x]) for x in Ls], marker='o', ms=3, capsize=2, color='#7570b3')
ax[5].set_xscale('log'); ax[5].set_xlabel('steps per level $L$'); ax[5].set_ylabel('loop area'); ax[5].set_title(r'(f) sweep-rate dependence, $\eta=0.04$', fontsize=8)
plt.tight_layout(); save(5)

# ---- Fig 6 contagion
e5 = L('exp5'); betas = [.5, 1, 2, 3, 4]; fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6)); cc = {'0.01': '#1b9e77', '0.02': '#d95f02', '0.04': '#7570b3'}
for e in ['0.01', '0.02', '0.04']:
    for topo, ls in [('er', '-'), ('ba', '--')]:
        m = [np.mean(np.array(e5[f'beta{b}_eta{e}_{topo}'])[:, 0]) for b in betas]
        ax[0].plot(betas, m, ls=ls, marker='o', ms=3, color=cc[e], label=fr'$\eta={e}$, {topo.upper()}')
ax[0].set_xlabel(r'social coupling $\beta$'); ax[0].set_ylabel('activated fraction of unexposed agents'); ax[0].set_title('(a) spread from 30% exposed agents', fontsize=8); ax[0].legend(frameon=False, fontsize=6)
fr = [.05, .1, .2, .3, .4, .5]
for e in ['0.02', '0.04']:
    m = [np.mean(e5['fsweep'][f'{f}_{e}']) for f in fr]; s = [np.std(e5['fsweep'][f'{f}_{e}']) for f in fr]
    ax[1].errorbar(fr, m, s, marker='o', ms=3, capsize=2, color=cc[e], label=fr'$\eta={e}$')
ax[1].set_xlabel('exposed fraction'); ax[1].set_ylabel('activated fraction of unexposed agents'); ax[1].set_title(r'(b) critical mass, $\beta=4$, ER', fontsize=8); ax[1].legend(frameon=False, fontsize=7)
plt.tight_layout(); save(6)

# ---- Fig 7 ablation + PRCC
e6 = L('exp6'); e7 = L('exp7'); fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.8), gridspec_kw={'width_ratios': [1, 1, 1.2]})
nm = list(e6.keys()); short = ['Full', 'Static W', r'$\eta=0$', r'$\rho=0$', r'$\lambda=0$', r'$\beta=0$']
ax[0].barh(range(6), [np.mean(np.array(e6[n]['hi'])[:, 0]) for n in nm], xerr=[np.std(np.array(e6[n]['hi'])[:, 0]) for n in nm], color='#1b9e77', capsize=2)
ax[0].set_yticks(range(6)); ax[0].set_yticklabels(short); ax[0].invert_yaxis(); ax[0].set_xlabel('CTA at $E=0.7$'); ax[0].set_title('(a) steady activation', fontsize=8)
gap = [np.array(e6[n]['ac']) - np.array(e6[n]['ct']) for n in nm]
ax[1].barh(range(6), [g.mean() for g in gap], xerr=[g.std() for g in gap], color='#d95f02', capsize=2); ax[1].set_yticks(range(6)); ax[1].set_yticklabels([]); ax[1].invert_yaxis()
ax[1].set_xlabel('CTA(acute) $-$ CTA(control)'); ax[1].set_title('(b) persistence gap', fontsize=8)
pr = prcc(e7['X'], np.array(e7['Y'])[:, 0]); lab = {'eta': r'$\eta$', 'delta': r'$\delta$', 'gamma': r'$\gamma$', 'rho': r'$\rho$', 'lam': r'$\lambda$', 'alpha': r'$\alpha$', 'beta': r'$\beta$', 'phi': r'$\varphi$', 'omega': r'$\omega$', 'kappa': r'$\kappa$', 'g': '$g$', 'theta0': r'$\bar\theta$', 'H0': '$H_0$', 'mu': r'$\mu$', 'nu': r'$\nu$', 'zeta': r'$\zeta$'}
o = np.argsort(-np.abs(pr)); ax[2].barh(range(len(o)), pr[o], color=['#1b9e77' if v > 0 else '#d95f02' for v in pr[o]]); ax[2].set_yticks(range(len(o))); ax[2].set_yticklabels([lab[e7['names'][i]] for i in o], fontsize=6.5)
ax[2].invert_yaxis(); ax[2].set_xlabel('PRCC with CTA'); ax[2].set_title('(c) global sensitivity', fontsize=8)
plt.tight_layout(); save(7)
print('figs done')
