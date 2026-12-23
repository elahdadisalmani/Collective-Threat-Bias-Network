"""Mean-field reduction of the NATN model (experiment E10).
Every agent is replaced by the average agent: state (A, B, W) with W the mean tie weight, social input
N = tanh(k W I (A + kappa B)), and the same equations as the agent-based model.  Fixed points are found from a
scalar equation in A; stability from the Jacobian of the 3-d map.  Heterogeneity of B across agents is ignored,
so the -nu|B_i - B_j| term of Eq. (7) vanishes."""
import os, json, numpy as np
from scipy.optimize import brentq
P0 = dict(S0=.55, C0=.65, H0=.5, theta=.45, I=.7, k=8., W0=.085, kappa=.5, alpha=.35, beta=.5, phi=.45, omega=.25, g=8.,
          gamma=.25, delta=.04, rho=.3, lam=.6, mu=2e-3, zeta=1e-2, psi=0., eta=.04, adapt=True)
sig = lambda x: 1 / (1 + np.exp(-x))

def drive(A, B, W, E, p):
    N = np.tanh(p['k'] * W * p['I'] * (A + p['kappa'] * B))
    H = p['H0'] * np.exp(-p['psi'] * B); C = p['C0'] * np.exp(-p['lam'] * B); S = np.clip(p['S0'] + p['rho'] * B, 0, 1)
    P = np.clip(E + p['alpha'] * B + p['beta'] * N - p['phi'] * C - p['omega'] * H, 0, 1)
    return sig(p['g'] * (S * P - p['theta']))

def step(x, E, p):
    A, B, W = x
    An = (1 - p['gamma']) * A + p['gamma'] * drive(A, B, W, E, p)
    Bn = np.clip((1 - p['delta']) * B + p['eta'] * A, 0, 1)
    Wn = np.clip(W + p['mu'] * B * B - p['zeta'] * (W - p['W0']), 0, 1) if p['adapt'] else p['W0']
    return np.array([An, Bn, Wn])

def Bof(A, p): return np.minimum(1.0, p['eta'] * A / p['delta'])
def Wof(B, p): return np.clip(p['W0'] + p['mu'] * B ** 2 / p['zeta'], 0, 1) if p['adapt'] else p['W0'] + 0 * B

def fixed_points(E, p, n=4001):
    A = np.linspace(0, 1, n); B = Bof(A, p); W = Wof(B, p)
    G = drive(A, B, W, E, p) - A
    roots = []
    for i in np.where(np.sign(G[:-1]) * np.sign(G[1:]) < 0)[0]:
        f = lambda a: drive(a, Bof(a, p), Wof(Bof(a, p), p), E, p) - a
        a = brentq(f, A[i], A[i + 1]); b = Bof(a, p); w = Wof(b, p)
        x = np.array([a, b, w]); J = np.zeros((3, 3)); h = 1e-6
        for j in range(3):
            d = np.zeros(3); d[j] = h; J[:, j] = (step(x + d, E, p) - step(x - d, E, p)) / (2 * h)
        roots.append((a, bool(np.max(np.abs(np.linalg.eigvals(J))) < 1)))
    return roots

def window(p, Es=np.linspace(0, 1, 401)):
    ok = [E for E in Es if sum(s for _, s in fixed_points(E, p)) >= 2]
    return (min(ok), max(ok)) if ok else None

def eta_c(p, grid=np.arange(0.010, 0.0801, 0.0005)):
    for e in grid:
        if window(dict(p, eta=e), np.linspace(0, 1, 201)) is not None: return float(e)

if __name__ == '__main__':
    os.makedirs('results', exist_ok=True); os.makedirs('figs', exist_ok=True)
    out = {}
    out['eta_c'] = {'adaptive': eta_c(P0), 'static': eta_c(dict(P0, adapt=False))}
    out['windows'] = {str(e): window(dict(P0, eta=e)) for e in (.02, .03, .04, .05, .06)}
    out['windows_static'] = {str(e): window(dict(P0, eta=e, adapt=False)) for e in (.02, .03, .04, .05, .06)}
    out['windows_psi1'] = {str(e): window(dict(P0, eta=e, psi=1.)) for e in (.02, .03, .04)}
    out['eta_c_psi'] = {str(ps): eta_c(dict(P0, psi=ps)) for ps in (0., .3, .6, 1.)}
    # collapse on eta/delta
    out['collapse'] = {f'{e}_{d}': window(dict(P0, eta=e, delta=d)) for e, d in [(.015, .02), (.03, .04), (.06, .08)]}
    # CTA on the lower stable branch at E = 0.7
    etas = [0, .01, .02, .03, .04, .05, .06]
    def low(E, p):
        st = [a for a, s in fixed_points(E, p) if s]; return min(st) if st else None
    out['cta_E07'] = {str(e): low(.7, dict(P0, eta=e)) for e in etas}
    # bifurcation diagram at eta = 0.04 (stable and unstable fixed points)
    Es = np.linspace(0, 1, 401); diag = {}
    for e in (.03, .04):
        diag[str(e)] = [[float(E), float(a), s] for E in Es for a, s in fixed_points(E, dict(P0, eta=e))]
    out['diagram'] = diag
    json.dump(out, open('results/meanfield.json', 'w'))
    print(json.dumps({k: v for k, v in out.items() if k != 'diagram'}, indent=1))
