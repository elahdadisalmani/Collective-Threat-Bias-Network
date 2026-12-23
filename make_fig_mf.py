"""Figure 9: mean-field analysis compared with the agent-based model."""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
from mean_field import P0, window
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 600, 'savefig.bbox': 'tight'})
os.makedirs('figs', exist_ok=True)
mf = json.load(open('results/meanfield.json')); e2 = json.load(open('results/exp2.json')); t = json.load(open('results/mf_tests.json'))
Es = np.linspace(0, 1, 21)
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6)); ax = ax.ravel()
# (a) bifurcation diagram eta = 0.04
d = np.array(mf['diagram']['0.04'], dtype=float)
st = d[d[:, 2] == 1]; un = d[d[:, 2] == 0]
ax[0].plot(st[:, 0], st[:, 1], '.', ms=1.5, color='#222222', label='mean field, stable')
ax[0].plot(un[:, 0], un[:, 1], '.', ms=1.5, color='#d95f02', label='mean field, unstable')
u = np.array(e2['loops']['0.04']['up']).mean(0); dn = np.array(e2['loops']['0.04']['dn']).mean(0)
ax[0].plot(Es, u, 'o', ms=3, mfc='none', color='#1b9e77', label='agent-based, increasing $E$')
ax[0].plot(Es, dn, 's', ms=3, mfc='none', color='#7570b3', label='agent-based, decreasing $E$')
ax[0].set_xlabel('$E$'); ax[0].set_ylabel('CTA'); ax[0].set_title(r'(a) bifurcation diagram, $\eta=0.04$', fontsize=8); ax[0].legend(frameon=False, fontsize=6, loc='upper left', bbox_to_anchor=(0.0, 1.0)); ax[0].set_ylim(0, 1.25); ax[0].set_yticks([0, .2, .4, .6, .8, 1])
# (b) windows in the (eta, E) plane
etas = np.arange(0.02, 0.0601, 0.0025); lo = []; hi = []; slo = []; shi = []
for e in etas:
    w = window(dict(P0, eta=e)); lo.append(w[0] if w else np.nan); hi.append(w[1] if w else np.nan)
    w = window(dict(P0, eta=e, adapt=False)); slo.append(w[0] if w else np.nan); shi.append(w[1] if w else np.nan)
ax[1].fill_between(etas, lo, hi, color='#222222', alpha=.15, label='mean field, adaptive links')
ax[1].plot(etas, slo, '--', color='#d95f02', lw=1, label='mean field, static links'); ax[1].plot(etas, shi, '--', color='#d95f02', lw=1)
abm = {0.03: (0.65, 0.80), 0.04: (0.40, 0.75), 0.05: (0.25, 0.70), 0.06: (0.20, 0.65)}
for e, (a, b) in abm.items(): ax[1].plot([e, e], [a, b], '-', lw=3, color='#1b9e77', solid_capstyle='butt', label='agent-based (adaptive links)' if e == 0.03 else None)
ax[1].set_xlabel(r'$\eta$'); ax[1].set_ylabel('bistable range of $E$'); ax[1].set_title('(b) bistable window', fontsize=8); ax[1].legend(frameon=False, fontsize=6, loc='lower left')
# (c) windows of ablated models at eta = 0.04
abl = [('full model', {}), ('static links', dict(adapt=False)), (r'$\lambda=0$', dict(lam=0.)), (r'$\rho=0$', dict(rho=0.)), (r'$\beta=0$', dict(beta=0.)), (r'$\eta=0$', dict(eta=0.))]
for i, (nm, kw) in enumerate(abl):
    p = dict(P0, eta=.04); p.update(kw); w = window(p, np.linspace(0, 1.5, 601))
    if w: ax[2].barh(i, max(w[1] - w[0], 0.01), left=w[0], color='#222222', height=.5)
    else: ax[2].text(0.03, i, 'no bistability', va='center', fontsize=6.5)
ax[2].axvline(0.5, color='#d95f02', lw=1, ls='--', label=r'residual $E=0.5$ (Table 3)'); ax[2].legend(frameon=False, fontsize=6.5, loc='lower right')
ax[2].set_yticks(range(len(abl))); ax[2].set_yticklabels([a for a, _ in abl]); ax[2].set_ylim(len(abl) - 0.5, -0.6); ax[2].set_xlim(0, 1); ax[2].set_xlabel(r'$E$ (mean-field bistable window, $\eta=0.04$)'); ax[2].set_title('(c) windows of ablated models', fontsize=8)
# (d) scaling test: same eta/delta
keys = list(t['scaling'].keys()); x = np.arange(len(keys))
for j, (nm, col) in enumerate([('lo', '#1b9e77'), ('hi', '#7570b3')]):
    m = [np.mean(t['scaling'][k][nm]) for k in keys]; s = [np.std(t['scaling'][k][nm]) for k in keys]
    ax[3].errorbar(x + (j - .5) * .12, m, s, fmt='o', capsize=3, color=col, label='low-activation start' if nm == 'lo' else 'high-activation start')
ax[3].set_xticks(x); ax[3].set_xticklabels([f'$\\eta={k.split("_")[0]}$\n$\\delta={k.split("_")[1]}$' for k in keys], fontsize=7); ax[3].set_ylim(0, 1); ax[3].set_ylabel('CTA at $t=1500$'); ax[3].set_title(r'(d) same $\eta/\delta=0.75$, $E=0.72$ (agent-based)', fontsize=8); ax[3].legend(frameon=False, fontsize=6.5, loc='upper center', ncol=1)
plt.tight_layout(); plt.savefig('figs/_f9.png'); plt.close()
Image.open('figs/_f9.png').convert('RGB').save('figs/Figure_9.tiff', dpi=(600, 600), compression='tiff_lzw'); os.remove('figs/_f9.png')
print('done')
