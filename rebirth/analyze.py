"""Runs every pre-registered quantity in README section 3 and writes out/report.md, out/results.json."""
import json, sys, time
from itertools import combinations
from pathlib import Path

import numpy as np
import machines as m

OUT = Path(__file__).parent / "out"


def stationary(K):
    p = np.full(len(K), 1 / len(K))
    for _ in range(200_000):
        q = p @ K
        if np.abs(q - p).sum() < 1e-13: break
        p = q
    return q / q.sum()


def eff(p):
    p = p[p > 0]
    return float(2 ** -(p * np.log2(p)).sum())


def flip(n):
    """index of the bitwise complement of each state"""
    l = m.lengths(n); i = np.arange(m.size(n))
    return 2 ** l - 1 + (2 ** l - 1 - (i - (2 ** l - 1)))


def ranks(v):
    _, inv, c = np.unique(np.round(v, 14), return_inverse=True, return_counts=True)
    return (np.cumsum(c) - (c - 1) / 2)[inv]


def within_length(p, q, n, perms=0, seed=0):
    """Mean Spearman over lengths 3.., complement pairs merged. Lengths where either side is constant are skipped."""
    rng = np.random.default_rng(seed); obs = []; null = np.zeros(perms); used = 0
    for l in range(3, n + 1):
        s = slice(2 ** l - 1, 2 ** (l + 1) - 1); h = 2 ** (l - 1)
        a = p[s][:h] + p[s][::-1][:h]; b = q[s][:h] + q[s][::-1][:h]
        if a.max() <= 0 or b.max() <= 0: continue
        a, b = ranks(a / a.max()), ranks(b / b.max())
        if a.std() == 0 or b.std() == 0: continue
        a = (a - a.mean()) / a.std(); b = (b - b.mean()) / b.std()
        obs.append((a * b).mean()); used += 1
        for i in range(perms): null[i] += (a * b[rng.permutation(h)]).mean()
    if not used: return None, None
    o = float(np.mean(obs))
    return o, float((1 + (null / used >= o - 1e-12).sum()) / (1 + perms)) if perms else None


def zones(n):
    l = m.lengths(n)
    return l >= 0.75 * n, l < 0.5 * n


def dip_touch(K, pi, n):
    """Exact. Rate of dips (high -> below n/2 -> high), and of dips that visit blank."""
    H, L = zones(n); mid = ~H & ~L; low = ~H
    A = np.eye(low.sum()) - K[np.ix_(low, low)]
    A[0] = 0; A[0, 0] = 1                       # blank: already touched
    b = np.zeros(low.sum()); b[0] = 1
    g = np.zeros(len(K)); g[low] = np.linalg.solve(A, b)
    res = []
    for v in (g, np.ones(len(K))):
        r = K[:, L] @ v[L]
        t = np.zeros(len(K))
        if mid.any(): t[mid] = np.linalg.solve(np.eye(mid.sum()) - K[np.ix_(mid, mid)], r[mid])
        res.append(float(pi[H] @ (r[H] + K[np.ix_(H, mid)] @ t[mid])))
    return res


def simulate_dips(K, pi, n, steps, seed=1):
    """[(start, end, lowest length)] for completed dips."""
    H, L = zones(n); l = m.lengths(n); C = K.cumsum(1); rng = np.random.default_rng(seed)
    hi = np.flatnonzero(H); w = pi[hi] / pi[hi].sum() if pi[hi].sum() > 0 else None
    if w is None: return []
    x = rng.choice(hi, p=w); start, low, out = x, n, []
    U = rng.random(steps)
    for u in U:
        x = min(int(np.searchsorted(C[x], u, "right")), len(K) - 1)
        if H[x]:
            if low < 0.5 * n: out.append((int(start), int(x), int(low)))
            start, low = x, n
        else: low = min(low, l[x])
    return out


def lcs(a, b):
    a, b = (m.name(z) for z in (a, b))
    for k in range(min(len(a), len(b)), 0, -1):
        if any(a[i:i + k] in b for i in range(len(a) - k + 1)): return k
    return 0


def carry(dips, n, seed=2):
    rng = np.random.default_rng(seed); out = {}
    for d in range(int(np.ceil(n / 2))):
        z = [q for q in dips if q[2] == d][:20000]
        if len(z) < 200: continue
        s = np.array([lcs(a, b) for a, b, _ in z]); e = [q[1] for q in z]
        r = np.array([lcs(q[0], e[i]) for q, i in zip(z, rng.permutation(len(z)))])
        out[d] = dict(dips=len(z), excess=float(s.mean() - r.mean()), se=float(np.sqrt((s.var() + r.var()) / len(z))))
    return out


def tree_exponent(pi, n):
    """slope of -log2 sum mu(prefix)^2 against depth; 1 = structureless, straight line = self-similar"""
    l = m.lengths(n); v = np.arange(len(pi)) - (2 ** l - 1); y = []
    D = range(1, n // 2 + 1)
    for d in D:
        k = l >= d; mu = np.bincount(v[k] >> (l[k] - d), pi[k], 2 ** d); mu /= mu.sum()
        y.append(-np.log2((mu ** 2).sum()))
    s, c = np.polyfit(list(D), y, 1)
    return dict(slope=float(s), r2=float(np.corrcoef(list(D), y)[0, 1] ** 2) if np.std(y) > 1e-9 else None)


def main(N=12, sizes=(4, 6, 8, 10, 12), tables=100_000):
    OUT.mkdir(exist_ok=True); R = {}; exits = {}; t0 = time.time()
    for k in m.MACHINES + ("uniform",):
        W = np.ones((m.size(N),) * 2) if k == "uniform" else m.raw(k, N, tables)
        if k in ("turing", "queue"): W[0] = m.exact_blank(k, N)
        r = R[k] = dict(size={}, degrade={}); exits[k] = W[0].copy()
        for n in sizes:
            K = m.kernel(W, n); pi = stationary(K); l = m.lengths(n)
            q = dict(pi_blank=float(pi[0]), mean_length=float(pi @ l), stay_blank=float(K[0, 0]))
            H = zones(n)[0]; q["pi_high"] = float(pi[H].sum())
            u, d = dip_touch(K, pi, n); q["dip_rate"] = d; q["dips_through_blank"] = u / d if d > 1e-300 else None
            back = pi * K[:, 0]; back[0] = 0; fwd = K[0].copy(); fwd[0] = 0
            q["eff_exits"] = eff(fwd / fwd.sum()); q["eff_predecessors"] = eff(back / back.sum())
            q["mean_exit_length"] = float(fwd @ l / fwd.sum()); q["mean_predecessor_length"] = float(back @ l / back.sum())
            q["hubs"] = [(m.name(i), float(pi[i])) for i in np.argsort(-pi)[:6]]
            q["tree"] = tree_exponent(pi, n)
            r["size"][n] = q
            if n == max(sizes):
                for c in range(n + 1):
                    s = slice(2 ** c - 1, 2 ** (c + 1) - 1); P = K[s]
                    r["degrade"][c] = dict(overlap=float(np.minimum(P, K[0]).sum(1).mean()),
                                           eff=float(np.mean([eff(p) for p in P])),
                                           blank_next=float(P[:, 0].mean()))
            if n == 10 and k != "uniform":
                r["carry"] = carry(simulate_dips(K, pi, n, 4_000_000), n)
            print(k, n, f"{time.time()-t0:.0f}s", {a: b for a, b in q.items() if a != "hubs"}, flush=True)
        del W, K
    pairs = {f"{a}-{b}": within_length(exits[a], exits[b], N, 5000) for a, b in combinations(m.MACHINES, 2)}
    noise = {}
    for k in ("turing", "queue"):
        A, B = (m.raw(k, 10, tables, h) for h in "ab")
        KA, KB = m.kernel(A, 10), m.kernel(B, 10)
        noise[k] = dict(tv_stationary=float(np.abs(stationary(KA) - stationary(KB)).sum() / 2),
                        tv_exits=float(np.abs(KA[0] - KB[0]).sum() / 2), exits_corr=within_length(A[0], B[0], 10)[0])
    json.dump(dict(machines=R, exit_agreement=pairs, sampling_noise=noise), open(OUT / "results.json", "w"), indent=1)
    print(pairs, noise)


if __name__ == "__main__":
    main()
