"""Figure 8 and Table 4 (erosion of social homeostatic capacity). Writes results/Table4_erosion.csv."""
import os, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 600, 'savefig.bbox': 'tight'})
trapz = getattr(np, 'trapezoid', None) or np.trapz   # numpy >= 2 renamed trapz to trapezoid
os.makedirs('figs', exist_ok=True)
d1 = json.load(open('results/psi1.json')); d2 = json.load(open('results/psi2.json')); d3 = json.load(open('results/psi3.json'))
PSI = d1['psi']; etas = d1['etas']; R = np.array(d1['R']); Es = np.linspace(0, 1, 21)
col = {0.0: '#444444', 0.3: '#1b9e77', 0.6: '#d95f02', 1.0: '#7570b3'}
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.4)); ax = ax.ravel()
for a, ps in enumerate(PSI):
    ax[0].errorbar(etas, R[a, :, :, 3].mean(1), R[a, :, :, 3].std(1), marker='o', ms=3, capsize=2, color=col[ps], label=fr'$\psi={ps}$')
    ax[1].errorbar(etas, R[a, :, :, 0].mean(1), R[a, :, :, 0].std(1), marker='o', ms=3, capsize=2, color=col[ps])
ax[0].set_xlabel(r'$\eta$'); ax[0].set_ylabel('mean social homeostatic capacity'); ax[0].set_title('(a) capacity at $E=0.7$', fontsize=8); ax[0].legend(frameon=False, fontsize=7)
ax[1].set_xlabel(r'$\eta$'); ax[1].set_ylabel('CTA'); ax[1].set_title('(b) activation at $E=0.7$', fontsize=8)
for ps, ls in [(0.0, '--'), (1.0, '-')]:
    u = np.array(d2[f'{ps}_0.04']['up']); dn = np.array(d2[f'{ps}_0.04']['dn'])
    ax[2].plot(Es, u.mean(0), ls=':', color=col[ps], marker='o', ms=2.5, label=fr'$\psi={ps}$, increasing $E$')
    ax[2].plot(Es, dn.mean(0), ls='-', color=col[ps], marker='s', ms=2.5, label=fr'$\psi={ps}$, decreasing $E$')
ax[2].set_xlabel('$E$'); ax[2].set_ylabel('CTA'); ax[2].set_title(r'(c) hysteresis loop, $\eta=0.04$', fontsize=8); ax[2].set_ylim(0, 1.32); ax[2].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax[2].legend(frameon=False, fontsize=6, loc='upper left', ncol=2, columnspacing=1.0, handlelength=1.8)
w = 0.38
for i, ps in enumerate(PSI):
    v = d3[f'{ps}_0.04']; ac = np.array(v['ac'])[:, 0]; ct = np.array(v['ct'])[:, 0]
    ax[3].bar(i - w / 2, ac.mean(), w, yerr=ac.std(), capsize=2, color='#d95f02', label='after acute phase' if i == 0 else None)
    ax[3].bar(i + w / 2, ct.mean(), w, yerr=ct.std(), capsize=2, color='#1b9e77', label='control' if i == 0 else None)
ax[3].set_xticks(range(4)); ax[3].set_xticklabels([str(p) for p in PSI]); ax[3].set_xlabel(r'erosion strength $\psi$'); ax[3].set_ylabel('CTA at $t=600$')
ax[3].set_title(r'(d) persistence at $E=0.5$, $\eta=0.04$', fontsize=8); ax[3].set_ylim(0, 1.2); ax[3].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax[3].legend(frameon=False, fontsize=7, loc='upper center', ncol=2)
plt.tight_layout(); plt.savefig('figs/_f8.png'); plt.close()
Image.open('figs/_f8.png').convert('RGB').save('figs/Figure_8.tiff', dpi=(600, 600), compression='tiff_lzw'); os.remove('figs/_f8.png')
# Table S1
rows = []
for e in (0.02, 0.03, 0.04):
    b = etas.index(e)
    for a, ps in enumerate(PSI):
        c = R[a, b, :, 0]; h = R[a, b, :, 3]
        u = np.array(d2[f'{ps}_{e}']['up']); dn = np.array(d2[f'{ps}_{e}']['dn'])
        ar = [trapz(dn[s] - u[s], Es) for s in range(len(u))]
        gap = dn.mean(0) - u.mean(0); wdw = Es[gap > 0.1]; win = f'{wdw[0]:.2f}-{wdw[-1]:.2f}' if len(wdw) else 'none'
        v = d3[f'{ps}_{e}']; ac = np.array(v['ac'])[:, 0]; ct = np.array(v['ct'])[:, 0]
        rows.append((e, ps, f'{h.mean():.3f}', f'{c.mean():.3f} ± {c.std():.3f}', f'{np.mean(ar):.3f} ± {np.std(ar):.3f}', win, f'{ac.mean():.3f} / {ct.mean():.3f}'))
with open('results/Table4_erosion.csv', 'w') as f:
    f.write('eta,psi,mean_H,CTA_E0.7,loop_area,bistable_window,CTA_after_acute/control\n')
    for r in rows: f.write(','.join(map(str, r)).replace(' ± ', '+-') + '\n')
print('| η | ψ | mean H (E = 0.7) | CTA (E = 0.7) | loop area | bistable E window | CTA after acute / control (E = 0.5) |'); print('|:--|:--|:--|:--|:--|:--|:--|')
for r in rows: print('| ' + ' | '.join(map(str, r)) + ' |')
