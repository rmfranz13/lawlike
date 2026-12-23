"""Known-answer checks. Run before believing anything: python selftest.py"""
import sys
import numpy as np
import machines as m
import analyze as a

bad = 0
def check(what, ok, info=""):
    global bad; bad += not ok
    print(f"  [{'ok' if ok else 'FAIL'}] {what} {info}")

rng = np.random.default_rng(0)
def mc(machine, x, N, k=60000):
    """Slow, independent re-implementation of the two exact machines."""
    c = np.zeros(m.size(N)); rnd = rng.random((k, 400))
    for r in rnd:
        out = x if machine == "edit" else ""; h = 0; ok = False
        for u in r:
            if len(out) > N: break
            if machine == "edit":
                op = int(u * 4)
                if op == 3: ok = True; break
                out = out + "01"[op] if op < 2 else out[:-1]
            else:
                op = int(u * 7)
                if op == 6: ok = True; break
                if op < 2: out += "01"[op]
                elif op == 2: out += x[h:h + 1]; h += 1
                elif op == 3: h += 1
                elif op == 4: out += x[h:]; h = len(x)
                else: out += out
        if ok: c[m.sid(out)] += 1
    return c / k

for k in ("edit", "copy"):
    for x in ("", "0110"):
        d = np.abs(m.raw(k, 6)[m.sid(x)] - mc(k, x, 6)).max()
        check(f"{k} exact weights match a simulation, x={x or 'blank'}", d < 0.008, f"max diff {d:.4f}")
# hand-made tables: entry = write*5 + action, action 4 = HALT, 0..3 = move*2 + state
import ctypes
def one(fn, table, x, N=6):
    t = np.array(table, np.uint8); W = np.zeros(m.size(N))
    getattr(m.lib(), fn)(ctypes.c_uint32(m.sid(x)), N, t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), 1,
                         W.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    return m.name(W.argmax()) if W.sum() else None
check("turing: eraser moving left wipes the string", one("turing_row", [4, 0, 0, 4, 4, 4], "0110") == "(blank)")
check("turing: halt at once, rewriting the newest bit as 1", one("turing_row", [14] * 6, "0110") == "0111")
check("queue: a copier with no stop rule never halts (it keeps reading its own output)",
      one("queue_row", [4, 7, 12, 4, 4, 4], "011") is None)
check("queue: halting at once gives blank", one("queue_row", [4] * 6, "011") == "(blank)")
K = np.array([[.5, .5, 0], [.25, .5, .25], [0, .5, .5]])
check("stationary distribution of a known chain", np.allclose(a.stationary(K), [.25, .5, .25]))
for k in ("edit", "copy"):
    K = m.kernel(m.raw(k, 6), 6); f = a.flip(6)
    check(f"{k} is symmetric under swapping 0 and 1", np.allclose(K, K[np.ix_(f, f)]))
z = rng.random(127); z = z + z[a.flip(6)]
s, _ = a.within_length(z, z ** 3, 6)
check("within-length correlation of a monotone pair is 1", abs(s - 1) < 1e-9)
u, d = a.dip_touch(m.kernel(m.raw("edit", 6), 6), a.stationary(m.kernel(m.raw("edit", 6), 6)), 6)
c = a.simulate_dips(m.kernel(m.raw("edit", 6), 6), a.stationary(m.kernel(m.raw("edit", 6), 6)), 6, 2_000_000)
sim = np.mean([z[2] == 0 for z in c])
check("exact dip-through-blank share matches simulation", abs(u / d - sim) < 0.03, f"{u/d:.3f} vs {sim:.3f}, {len(c)} dips")
sys.exit(bad)
