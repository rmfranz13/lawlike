/* Raw transition weights W[y] = P(random program on input x halts with output y), y up to N bits.
   State id of a string with length l and value v (oldest bit most significant): 2^l - 1 + v. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define ID(l, v) (((1u << (l)) - 1u) + (v))

static void split(uint32_t id, int *l, uint32_t *v) {
    int k = 0;
    while (((2u << k) - 1u) <= id) k++;
    *l = k; *v = id - ((1u << k) - 1u);
}

/* copy: 7 equiprobable symbols {0, 1, copy bit, skip bit, copy rest, double, HALT}.
   Exact: (head, output) is Markov, and every move is a no-op or makes (len, head) larger. */
void copy_row(uint32_t x, int N, double *W) {
    int lx; uint32_t vx; split(x, &lx, &vx);
    size_t S = (2u << N) - 1u;
    double *f = calloc(S * (lx + 1), sizeof(double));
    const double q = 1.0 / 7;
#define F(h, l, v) f[(size_t)(h) * S + ID(l, v)]
    F(0, 0, 0) = 1;
    for (int l = 0; l <= N; l++) for (int h = 0; h <= lx; h++) for (uint32_t v = 0; v < (1u << l); v++) {
        double m = F(h, l, v);
        if (m == 0) continue;
        int noop = (h == lx) * 3 + (l == 0);          /* copy, skip, rest at end; double of empty */
        m /= 1 - noop * q;
        W[ID(l, v)] += m * q;
        if (l < N) { F(h, l + 1, 2 * v) += m * q; F(h, l + 1, 2 * v + 1) += m * q; }
        if (h < lx) {
            uint32_t b = (vx >> (lx - 1 - h)) & 1;
            if (l < N) F(h + 1, l + 1, 2 * v + b) += m * q;
            F(h + 1, l, v) += m * q;
            int r = lx - h;
            if (l + r <= N) F(lx, l + r, (v << r) | (vx & ((1u << r) - 1))) += m * q;
        }
        if (l > 0 && 2 * l <= N) F(h, 2 * l, (v << l) | v) += m * q;
    }
    free(f);
}

static uint64_t next(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
/* a table is 6 entries (state*3 + symbol), each uniform over 3 writes x (4 move/state pairs + HALT) */
void tables(uint64_t seed, int n, uint8_t *t) {
    for (int i = 0; i < 6 * n; i++) t[i] = next(&seed) % 15;
}

#define CAP 400
/* turing: tape symbols 0 = blank, 1 = bit 0, 2 = bit 1. Head starts on the newest bit.
   Output = the non-blank symbols left on the tape, in order. */
void turing_row(uint32_t x, int N, const uint8_t *t, int n, double *W) {
    int lx; uint32_t vx; split(x, &lx, &vx);
    enum { M = 2 * CAP + 64 };
    uint8_t tape[M]; memset(tape, 0, M);
    int o = CAP + 16;
    for (int i = 0; i < n; i++) {
        const uint8_t *T = t + 6 * i;
        for (int j = 0; j < lx; j++) tape[o + j] = 1 + ((vx >> (lx - 1 - j)) & 1);
        int p = lx ? o + lx - 1 : o, lo = o, hi = lx ? o + lx - 1 : o, s = 0, halted = 0;
        for (int k = 0; k < CAP; k++) {
            int e = T[3 * s + tape[p]], a = e % 5;
            tape[p] = e / 5;
            if (a == 4) { halted = 1; break; }
            s = a & 1; p += (a & 2) ? 1 : -1;
            if (p < lo) lo = p; if (p > hi) hi = p;
        }
        if (halted) {
            int l = 0; uint32_t v = 0;
            for (int j = lo; j <= hi && l <= N; j++) if (tape[j]) { v = 2 * v + tape[j] - 1; l++; }
            if (l <= N) W[ID(l, v)] += 1;
        }
        memset(tape + lo, 0, hi - lo + 1);
    }
}

/* queue: head reads x, then the machine's own output. Symbol 0 = nothing left, 1 = bit 0, 2 = bit 1.
   write 0 = emit nothing; move bit = consume the symbol or stay. Output = emitted bits only. */
void queue_row(uint32_t x, int N, const uint8_t *t, int n, double *W) {
    int lx; uint32_t vx; split(x, &lx, &vx);
    uint8_t buf[64];
    for (int j = 0; j < lx; j++) buf[j] = 1 + ((vx >> (lx - 1 - j)) & 1);
    for (int i = 0; i < n; i++) {
        const uint8_t *T = t + 6 * i;
        int p = 0, end = lx, s = 0;
        for (int k = 0; k < CAP; k++) {
            int e = T[3 * s + (p < end ? buf[p] : 0)], a = e % 5, w = e / 5;
            if (w) { if (end - lx == N) break; buf[end++] = w; }
            if (a == 4) {
                uint32_t v = 0;
                for (int j = lx; j < end; j++) v = 2 * v + buf[j] - 1;
                W[ID(end - lx, v)] += 1;
                break;
            }
            s = a & 1;
            if ((a & 2) && p < end) p++;
        }
    }
}
