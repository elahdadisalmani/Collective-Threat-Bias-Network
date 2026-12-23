"""NATN: Neuro-inspired Adaptive Threat Network (agent-based model).
psi > 0 lets social homeostatic capacity erode with accumulated bias (supplementary analysis); psi = 0 is the model of the main text."""
import numpy as np, networkx as nx

DEF = dict(N=150, T=400, deg=8, eta=0.03, H0=0.5, g=8.0, theta0=0.45,
           gamma=.25, delta=.04, rho=.3, lam=.6, alpha=.35, beta=.5, phi=.45, omega=.25, kappa=.5,
           mu=2e-3, nu=1e-3, zeta=1e-2, ac=0.5, A0=.05, B0=.02, topo='er', seed=0,
           frac_exposed=1.0, expose='random', adapt_net=True, psi=0.0)

def make_adj(rng, N, deg, topo, seed):
    if topo == 'er':
        a = (rng.random((N, N)) < deg/(N-1)).astype(float); np.fill_diagonal(a, 0)
    elif topo == 'ws':
        G = nx.watts_strogatz_graph(N, deg, 0.1, seed=int(seed)); a = nx.to_numpy_array(G)
    elif topo == 'ba':
        G = nx.barabasi_albert_graph(N, deg//2, seed=int(seed)); a = nx.to_numpy_array(G)
    return a

def simulate(Efun=lambda t: 0.3, init=None, return_state=False, **kw):
    p = dict(DEF); p.update(kw)
    N, T = p['N'], p['T']
    rng = np.random.default_rng(p['seed'])
    tn = lambda m, s: np.clip(rng.normal(m, s, N), 0, 1)
    S0, C0, I = tn(.55, .08), tn(.65, .08), tn(.70, .10)
    th = rng.normal(p['theta0'], .05, N)
    Hb = tn(p['H0'], .08)
    a = make_adj(rng, N, p['deg'], p['topo'], p['seed'])
    W0 = a * rng.uniform(.05, .12, (N, N)); W = W0.copy()
    # exposure mask
    k = int(round(p['frac_exposed'] * N))
    if p['expose'] == 'hubs':
        idx = np.argsort(-a.sum(0))[:k]
    else:
        idx = rng.choice(N, k, replace=False)
    s = np.zeros(N); s[idx] = 1.0
    if init is None:
        A = np.clip(p['A0'] * 2 * rng.random(N), 0, 1); B = np.clip(p['B0'] * 2 * rng.random(N), 0, 1)
    else:
        A = np.full(N, init[0]) + 0.0; B = np.full(N, init[1]) + 0.0
        A = np.clip(A + rng.normal(0, .01, N), 0, 1); B = np.clip(B + rng.normal(0, .01, N), 0, 1)
    S = np.clip(S0 + p['rho'] * B, 0, 1); C = C0 * np.exp(-p['lam'] * B); H = Hb * np.exp(-p['psi'] * B)
    out = np.zeros((T, 7))
    for t in range(T):
        E = Efun(t) * s
        Nn = np.tanh(W @ (I * (A + p['kappa'] * B)))
        P = np.clip(E + p['alpha'] * B + p['beta'] * Nn - p['phi'] * C - p['omega'] * H, 0, 1)
        An = (1 - p['gamma']) * A + p['gamma'] / (1 + np.exp(-p['g'] * (S * P - th)))
        Bn = np.clip((1 - p['delta']) * B + p['eta'] * A, 0, 1)
        Sn = np.clip(S0 + p['rho'] * B, 0, 1); Cn = C0 * np.exp(-p['lam'] * B); Hn = Hb * np.exp(-p['psi'] * B)
        if p['adapt_net']:
            dW = a * (p['mu'] * np.outer(B, B) - p['nu'] * np.abs(B[:, None] - B[None, :])) - p['zeta'] * (W - W0) * (a > 0)
            Wn = np.clip(W + dW, 0, 1); np.fill_diagonal(Wn, 0)
        else:
            Wn = W
        A, B, S, C, W, H = An, Bn, Sn, Cn, Wn, Hn
        out[t] = (A.mean(), B.mean(), (A >= p['ac']).mean(), A.var(), B.var(), Nn.mean(), H.mean())
    if return_state:
        return out, dict(A=A, B=B, W=W, a=a, s=s, S=S, C=C)
    return out
