"""Build (and cache) the raw transition matrices. States: see machines.c."""
import ctypes, os, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
CACHE = Path(os.environ.get("REBIRTH_CACHE", HERE / "cache"))
MACHINES = ("edit", "copy", "turing", "queue")
SEEDS = {"a": 20261223, "b": 777000111}


def size(n): return 2 ** (n + 1) - 1
def sid(s): return 2 ** len(s) - 1 + (int(s, 2) if s else 0)
def lengths(n): return np.repeat(np.arange(n + 1), 2 ** np.arange(n + 1))


def name(i):
    l = int(i + 1).bit_length() - 1
    return format(int(i) - (2 ** l - 1), f"0{l}b") if l else "(blank)"


def lib():
    CACHE.mkdir(exist_ok=True)
    so = CACHE / "machines.so"
    src = HERE / "machines.c"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", str(so), str(src)], check=True)
    return ctypes.CDLL(str(so))


def edit_raw(N):
    """Exact: W = q (I - q (push0 + push1 + pop))^-1 with q = 1/4. Never exceeds N bits en route."""
    S = size(N)
    A = np.eye(S)
    for i in range(S):
        l = int(i + 1).bit_length() - 1
        v = i - (2 ** l - 1)
        A[i, (2 ** (l - 1) - 1 + v // 2) if l else 0] -= 0.25
        if l < N:
            A[i, 2 ** (l + 1) - 1 + 2 * v] -= 0.25
            A[i, 2 ** (l + 1) + 2 * v] -= 0.25
    return 0.25 * np.linalg.inv(A)


def raw(machine, N, tables=100_000, half="a"):
    """W[x, y]. Sampled machines are divided by the table count, so rows sum to the kept mass."""
    tag = f"{machine}_{N}" + (f"_{tables}_{half}" if machine in ("turing", "queue") else "")
    f = CACHE / f"{tag}.npy"
    L = lib()
    if f.exists():
        return np.load(f)
    if machine == "edit":
        W = edit_raw(N)
    else:
        S = size(N)
        W = np.zeros((S, S))
        dp = ctypes.POINTER(ctypes.c_double)
        if machine == "copy":
            def row(x): L.copy_row(ctypes.c_uint32(x), N, W[x].ctypes.data_as(dp))
        else:
            # short states get 30x more tables: their rows are cheap and matter most
            big = np.zeros(6 * tables * 30, np.uint8)
            up = ctypes.POINTER(ctypes.c_uint8)
            L.tables(ctypes.c_uint64(SEEDS[half]), tables * 30, big.ctypes.data_as(up))
            fn = getattr(L, machine + "_row")
            def row(x):
                m = tables * (30 if x < size(4) else 1)
                fn(ctypes.c_uint32(x), N, big.ctypes.data_as(up), m, W[x].ctypes.data_as(dp))
                W[x] /= m
        with ThreadPoolExecutor(os.cpu_count()) as ex:
            list(ex.map(row, range(S)))
    np.save(f, W)
    return W


def exact_blank(machine, N):
    """Blank's exits from ALL 15^6 tables, so the exit comparison has no sampling noise."""
    f = CACHE / f"{machine}_{N}_blank.npy"
    if f.exists(): return np.load(f)
    L = lib(); W = np.zeros(size(N)); T = 15 ** 6
    i = np.arange(T); t = np.stack([(i // 15 ** j % 15) for j in range(6)], 1).astype(np.uint8)
    getattr(L, machine + "_row")(ctypes.c_uint32(0), N, t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), T,
                                 W.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
    np.save(f, W / T)
    return W / T


def kernel(W, n):
    """Keep outputs of at most n bits and renormalise (Solomonoff-style)."""
    K = W[:size(n), :size(n)]
    return K / K.sum(1, keepdims=True)
