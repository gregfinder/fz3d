/* fz3d: lossless coder for cubic uint8 CT chunks, made for sharp, low-noise scans.
 * A linear prediction is kept at 1/4096 of a grey level. Its fraction selects the symbol
 * distribution, so a low-noise scan does not lose what rounding the prediction throws away.
 * Rows are decoded in waves t = y + 4z, up to 32 rows at once.
 * FORMAT.md describes the bytes. The code that depends on the CPU is in fz3d_impl.h, compiled
 * once per instruction set below and chosen at run time. */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off") /* same encoder decisions on every CPU */
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
#include "fz3d.h"
#if defined(_MSC_VER) && !defined(__clang__)
/* the kernels use GCC and Clang extensions; with MSVC alone, callers get an error instead */
size_t fz3d_bound(int e) { return (size_t)e * e * e * 2 + 65536; }
int fz3d_encode(const uint8_t *s, int e, uint8_t *o, size_t c, size_t *n) {
    (void)s;
    (void)e;
    (void)o;
    (void)c;
    (void)n;
    return -1;
}
int fz3d_decode(const uint8_t *i, size_t n, uint8_t *d, int e) {
    (void)i;
    (void)n;
    (void)d;
    (void)e;
    return -1;
}
const char *fz3d_kernels(void) { return "none"; }
int fz3d_use_kernels(const char *name) {
    (void)name;
    return -1;
}
#else
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "fz3d_cdf.h"
#if defined(__x86_64__) && !defined(FZ3D_NO_SIMD)
#include <immintrin.h>
#define FZ_X86 1
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(FZ3D_NO_SIMD)
#include <arm_neon.h>
#define FZ_NEON 1
#endif
#define INLINE static inline __attribute__((always_inline))
/* fixed by the format */
enum {
    FZ_K = 24 /* noise classes */,
    HP = 8,
    LHP = 3 /* half phases */,
    TB = 10 /* table bits */,
    WS = 2 /* coded weight step 2^-(12-WS) */,
    RA = 3 /* rows above */,
    RB = 3 /* previous slice: rows -RB..RB */,
    RC = 2,
    PC = 3 /* two slices back: rows, pairs per row */
};
/* encoder choices */
enum { KEEP = 36 /* pairs kept in the main model */, STRIDE = 6 /* the fit reads every STRIDE-th row */ };
enum {
    FB = 12,
    PADX = 8,
    PADY = 4,
    NP = 4 * RA + 4 * (2 * RB + 1) + PC * (2 * RC + 1),
    NT = 2 * NP + 3,
    NF = NT + 1,
    NTAB = FZ_K * HP,
    LOW = 1 << 15,
    DL = 4
};
typedef struct {
    int e, rp, sp;
    uint16_t *v;
    uint8_t *r;
} plane; /* padded values and residual magnitudes */
#define AT(p, z, y, x) (((ptrdiff_t)(z) + 2) * (p)->sp + ((ptrdiff_t)(y) + PADY) * (p)->rp + (x) + PADX)
/* pairs: rows above (3), previous slice (7), two back (5) */
static void pair_offsets(const plane *p, ptrdiff_t o[NP]) {
    int n = 0;
    for (int dy = 1; dy <= RA; dy++)
        for (int k = 0; k < 4; k++) o[n++] = -(ptrdiff_t)dy * p->rp - 3 + 2 * k;
    for (int dy = -RB; dy <= RB; dy++)
        for (int k = 0; k < 4; k++) o[n++] = -(ptrdiff_t)p->sp + dy * p->rp - 3 + 2 * k;
    for (int dy = -RC; dy <= RC; dy++)
        for (int k = 0; k < PC; k++) o[n++] = -2 * (ptrdiff_t)p->sp + dy * p->rp - (PC - 1) + 2 * k;
}
static int plane_new(plane *p, int e) {
    p->e = e;
    p->rp = e + 2 * PADX;
    p->sp = p->rp * (e + 2 * PADY);
    size_t n = (size_t)p->sp * (e + 2) + 64;
    p->v = calloc(n, 2);
    p->r = calloc(n, 1);
    return p->v && p->r;
}
static void plane_free(plane *p) {
    free(p->v);
    free(p->r);
}
/* what a row sees outside the chunk; depends only on finished rows */
static void row_begin(plane *p, int z, int y) {
    if (y == 0)
        for (int k = 1; k <= 3; k++)
            if (z) memcpy(p->v + AT(p, z, -k, -PADX), p->v + AT(p, z - 1, 0, -PADX), 2 * (size_t)p->rp);
}
static void row_end(plane *p, int z, int y) {
    uint16_t *a = p->v + AT(p, z, y, 0);
    const int e = p->e;
    for (int k = 1; k <= PADX; k++) a[-k] = a[0], a[e - 1 + k] = a[e - 1];
    if (y == e - 1)
        for (int k = 0; k < PADY; k++) memcpy(p->v + AT(p, z, e + k, -PADX), a - PADX, 2 * (size_t)p->rp);
    if (z == 0)
        for (int yy = y ? y : -3; yy <= (y == e - 1 ? e + PADY - 1 : y); yy++)
            memcpy(p->v + AT(p, -1, yy, -PADX), a - PADX, 2 * (size_t)p->rp);
}
/* ---- shared kernels ---- */
typedef struct {
    int n;
    ptrdiff_t o[NP];
    int16_t w[2 * NP];
} taps; /* the pairs in use */
static inline int level(int above, int left, int sh) {
    const int q = (above >> sh) + (left >> sh);
    return q > 127 ? 127 : q;
}
/* prediction (12 fraction bits) -> base value, sign flip, half phase */
static inline void split(int32_t P, int *base, int *flip, int *h) {
    int b = (P + 2048) >> FB;
    b = b < 0 ? 0 : b > 255 ? 255 : b;
    int f = P - (b << FB);
    *flip = f < 0;
    f = f < 0 ? -f : f;
    f = (f * HP) >> (FB - 1);
    *h = f > HP - 1 ? HP - 1 : f;
    *base = b;
}
static inline int mag(int32_t P, int v) {
    int d = (v << FB) - P;
    d = (d < 0 ? -d : d) >> 9;
    return d > 255 ? 255 : d;
}
/* ---- distributions: shape s, scale index g; sigma = 2^(g/6 - 4) ---- */
enum { NSH = 8, NG = 60, DW = 96 };
static const uint32_t inv_frac[6] = {65536, 58386, 52016, 46341, 41285, 36781}; /* 2^(-i/6) */
static inline uint32_t cdf_at(int s, int g, int32_t q16) {                      /* q16: argument in 1/(4*HP) voxel */
    const uint64_t inv =
        ((uint64_t)inv_frac[g % 6] << 4 << 5) >> (g / 6); /* 32 grid steps per unit / sigma, 16-bit fraction */
    int64_t t = (int64_t)q16 * (int64_t)inv / (4 * HP) + ((int64_t)1024 << 16);
    if (t <= 0) return 0;
    if (t >= ((int64_t)2048 << 16)) return 65535;
    const int i = (int)(t >> 16);
    const uint32_t f = (uint32_t)(t & 65535);
    return (uint32_t)(((uint64_t)fz3d_cdf[s][i] * (65536 - f) + (uint64_t)fz3d_cdf[s][i + 1] * f) >> 16);
}
/* frequencies of d = -DW..DW (index d+DW); index 2DW+1 is the escape. Sum is 2^TB. */
static void make_freq(int s, int g, int h, uint16_t *fr) {
    const int M = 1 << TB;
    int sum = 1, best = DW;
    memset(fr, 0, 2 * (2 * DW + 2));
    fr[2 * DW + 1] = 1;
    uint32_t a = cdf_at(s, g, (-DW) * 4 * HP - 2 * HP - (2 * h + 1));
    for (int d = -DW; d <= DW; d++) {
        const uint32_t b = cdf_at(s, g, d * 4 * HP + 2 * HP - (2 * h + 1));
        const int f = (int)(((b - a) * (uint32_t)(M - 1) + 32768) >> 16);
        a = b;
        fr[d + DW] = (uint16_t)f;
        sum += f;
        if (fr[d + DW] > fr[best]) best = d + DW;
    }
    fr[best] = (uint16_t)(fr[best] + M - sum);
}
static uint8_t expand8[256][8], expand4[16][16]; /* lane i takes the word numbered by the set bits below i */
/* every table the format can name, built once */
static uint16_t (*freq_tab)[HP][2 * DW + 2];
static uint8_t (*freq_span)[HP][2];
static int tables_init(void) {
    static int lock;
    if (__atomic_load_n(&freq_tab, __ATOMIC_ACQUIRE)) return 1;
    while (__atomic_exchange_n(&lock, 1, __ATOMIC_ACQUIRE));
    if (!freq_tab) {
        uint16_t (*t)[HP][2 * DW + 2] = malloc(sizeof(*t) * NSH * NG);
        freq_span = malloc(sizeof(*freq_span) * NSH * NG);
        if (t && freq_span) {
            for (int i = 0; i < NSH * NG; i++)
                for (int h = 0; h < HP; h++) {
                    make_freq(i / NG, i % NG, h, t[i][h]);
                    int a = 0, b = 2 * DW;
                    while (a < DW && !t[i][h][a]) a++;
                    while (b > DW && !t[i][h][b]) b--;
                    freq_span[i][h][0] = (uint8_t)a;
                    freq_span[i][h][1] = (uint8_t)b;
                }
            for (int b = 0; b < 256; b++)
                for (int i = 0, k = 0; i < 8; i++)
                    if (b >> i & 1) expand8[b][i] = (uint8_t)k++;
            for (int b = 0; b < 16; b++)
                for (int i = 0, k = 0; i < 4; i++) {
                    expand4[b][4 * i] = expand4[b][4 * i + 1] = expand4[b][4 * i + 2] = expand4[b][4 * i + 3] = 255;
                    if (b >> i & 1)
                        expand4[b][4 * i] = (uint8_t)(2 * k), expand4[b][4 * i + 1] = (uint8_t)(2 * k + 1), k++;
                }
            __atomic_store_n(&freq_tab, t, __ATOMIC_RELEASE);
        } else free(t);
    }
    __atomic_store_n(&lock, 0, __ATOMIC_RELEASE);
    return freq_tab != NULL;
}
/* ---- bits ---- */
typedef struct {
    uint8_t *p;
    size_t n;
    unsigned b;
} bw;
static void put(bw *w, unsigned v, int k) {
    while (k--) {
        if (!w->b) w->p[w->n++] = 0;
        w->p[w->n - 1] |= (uint8_t)(((v >> k) & 1) << (7 - w->b));
        w->b = (w->b + 1) & 7;
    }
}
static void rice(bw *w, unsigned v, int k) {
    unsigned q = v >> k;
    if (q > 20) {
        put(w, (1u << 21) - 1, 21);
        put(w, v, 20);
        return;
    }
    while (q--) put(w, 1, 1);
    put(w, 0, 1);
    put(w, v, k);
}
typedef struct {
    const uint8_t *p;
    size_t n, i;
    unsigned b;
    int bad;
} br;
static unsigned get(br *r, int k) {
    unsigned v = 0;
    while (k--) {
        if (r->i >= r->n) {
            r->bad = 1;
            return 0;
        }
        v = v * 2 + ((r->p[r->i] >> (7 - r->b)) & 1);
        if (++r->b == 8) r->b = 0, r->i++;
    }
    return v;
}
static unsigned unrice(br *r, int k) {
    unsigned q = 0;
    while (get(r, 1))
        if (++q == 21) return get(r, 20);
    return (q << k) | get(r, k);
}
typedef struct {
    uint64_t keep;
    int16_t w[2][NT + 1];
    int32_t bias[2];
    uint8_t sh, th[FZ_K];
    uint8_t s[FZ_K], g[FZ_K];
} params;
static int rice_k(const int16_t *w, int n, uint64_t kp) {
    double m = 0;
    int c = 0;
    for (int i = 0; i < n; i++)
        if (kp >> (i / 2) & 1) m += abs(w[i] >> WS), c++;
    if (!c) return 0;
    m = 2 * m / c;
    int k = 0;
    while (k < 12 && (1 << k) < m * .7) k++;
    return k;
}
static void put_group(bw *b, const int16_t *w, int n, uint64_t kp) {
    int k = rice_k(w, n, kp);
    put(b, k, 4);
    for (int i = 0; i < n; i++)
        if (kp >> (i / 2) & 1) {
            int v = w[i] >> WS;
            rice(b, v < 0 ? -2 * v - 1 : 2 * v, k);
        }
}
static void get_group(br *b, int16_t *w, int n, uint64_t kp) {
    int k = get(b, 4);
    for (int i = 0; i < n; i++)
        if (kp >> (i / 2) & 1) {
            unsigned u = unrice(b, k);
            int v = (u & 1) ? -(int)((u + 1) / 2) : (int)(u / 2);
            w[i] = (int16_t)(v * (1 << WS));
        }
}
static const int groups[][2] = {{0, 2},
                                {2, 4},
                                {6, 2},
                                {8, 8 * (RA - 1)},
                                {8 * RA, 8 * (RB - 1)},
                                {8 * RA + 8 * (RB - 1), 8},
                                {8 * RA + 8 * RB, 8},
                                {8 * RA + 8 * (RB + 1), 8},
                                {8 * RA + 8 * (RB + 2), 8 * (RB - 1)},
                                {8 * RA + 8 * (2 * RB + 1), 2 * PC * (2 * RC + 1)},
                                {2 * NP, 3}};
static void put_params(bw *b, const params *P) {
    for (int k = 0; k < NP; k++) put(b, P->keep >> k & 1, 1);
    for (int z = 0; z < 2; z++) {
        for (unsigned i = 0; i < sizeof groups / sizeof *groups; i++)
            if (z || groups[i][0] < 8 * RA || groups[i][0] >= 2 * NP)
                put_group(b, P->w[z] + groups[i][0], groups[i][1],
                          z && groups[i][0] < 2 * NP ? P->keep >> (groups[i][0] / 2) : ~0ull);
        put(b, (unsigned)(P->bias[z] >> 6) & 0xFFFF, 16);
    }
    put(b, P->sh, 4);
    int prev = 0;
    for (int i = 0; i < FZ_K - 1; i++) {
        rice(b, P->th[i] - prev, 1);
        prev = P->th[i];
    }
    int pg = 24;
    for (int i = 0; i < FZ_K; i++) {
        put(b, P->s[i], 3);
        int d = P->g[i] - pg;
        rice(b, d < 0 ? -2 * d - 1 : 2 * d, 1);
        pg = P->g[i];
    }
}
static int get_params(br *b, params *P) {
    memset(P, 0, sizeof *P);
    for (int k = 0; k < NP; k++) P->keep |= (uint64_t)get(b, 1) << k;
    for (int z = 0; z < 2; z++) {
        for (unsigned i = 0; i < sizeof groups / sizeof *groups; i++)
            if (z || groups[i][0] < 8 * RA || groups[i][0] >= 2 * NP)
                get_group(b, P->w[z] + groups[i][0], groups[i][1],
                          z && groups[i][0] < 2 * NP ? P->keep >> (groups[i][0] / 2) : ~0ull);
        P->bias[z] = (int32_t)(int16_t)get(b, 16) * 64;
    }
    P->sh = (uint8_t)get(b, 4);
    int prev = 0;
    for (int i = 0; i < FZ_K - 1; i++) {
        prev += (int)unrice(b, 1);
        if (prev < 0 || prev > 127) return -1;
        P->th[i] = (uint8_t)prev;
    }
    int pg = 24;
    for (int i = 0; i < FZ_K; i++) {
        P->s[i] = (uint8_t)get(b, 3);
        unsigned u = unrice(b, 1);
        pg += (u & 1) ? -(int)((u + 1) / 2) : (int)(u / 2);
        if (pg < 0 || pg >= NG) return -1;
        P->g[i] = (uint8_t)pg;
    }
    return b->bad ? -1 : 0;
}
static void make_taps(const plane *p, const params *P, taps t[2]) {
    ptrdiff_t o[NP];
    pair_offsets(p, o);
    for (int z = 0; z < 2; z++) {
        t[z].n = 0;
        for (int k = 0; k < (z ? NP : 4 * RA); k++)
            if (!z || P->keep >> k & 1) {
                const int i = t[z].n++;
                t[z].o[i] = o[k];
                t[z].w[2 * i] = P->w[z][2 * k];
                t[z].w[2 * i + 1] = P->w[z][2 * k + 1];
            }
    }
}
static void make_lut(const params *P, uint8_t lut[128]) {
    for (int a = 0, c = 0; a < 128; a++) {
        while (c < FZ_K - 1 && a > P->th[c]) c++;
        lut[a] = (uint8_t)c;
    }
}
/* wave t: lanes z = z0.. with y = t - 4z */
static inline int wave(int t, int e, int *z0) {
    int a = t - (e - 1);
    a = a > 0 ? (a + DL - 1) / DL : 0;
    int b = t / DL;
    if (b > e - 1) b = e - 1;
    *z0 = a;
    return b - a + 1;
}
size_t fz3d_bound(int e) { return (size_t)e * e * e * 2 + 65536; }
enum { SB = 512 };
static float (*cost_tab)[HP][2 * DW + 2 + 16]; /* [s*NG+g]; sixteen zeros at the end, since rows are read in sixteens */
static void cost_init(void) {
    tables_init();
    static int lock;
    if (__atomic_load_n(&cost_tab, __ATOMIC_ACQUIRE)) return;
    while (__atomic_exchange_n(&lock, 1, __ATOMIC_ACQUIRE));
    if (cost_tab) {
        __atomic_store_n(&lock, 0, __ATOMIC_RELEASE);
        return;
    }
    float (*t)[HP][2 * DW + 2 + 16] = calloc(NSH * NG, sizeof(*t));
    uint16_t f[2 * DW + 2];
    if (t)
        for (int s = 0; s < NSH; s++)
            for (int g = 0; g < NG; g++)
                for (int h = 0; h < HP; h++) {
                    make_freq(s, g, h, f);
                    for (int d = 0; d < 2 * DW + 2; d++)
                        t[s * NG + g][h][d] = f[d] ? (float)(TB - log2(f[d])) : (float)(TB + 8);
                }
    __atomic_store_n(&cost_tab, t, __ATOMIC_RELEASE);
    __atomic_store_n(&lock, 0, __ATOMIC_RELEASE);
}
static void put32(uint8_t *p, uint32_t v) { memcpy(p, &v, 4); }
static uint32_t rd32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
typedef struct {
    uint32_t rcp, max;
    uint16_t bias, cmpl;
    uint8_t shift, esc;
} esym; /* division-free rANS step */
static void esym_init(esym *t, uint32_t c, uint32_t f, int is_esc) {
    t->max = f << (31 - TB);
    t->cmpl = (uint16_t)((1u << TB) - f);
    t->esc = (uint8_t)is_esc;
    if (f < 2) t->rcp = ~0u, t->shift = 0, t->bias = (uint16_t)(c + (1u << TB) - 1);
    else {
        int sh = 0;
        while (f > (1u << sh)) sh++;
        t->rcp = (uint32_t)(((1ull << (sh + 31)) + f - 1) / f);
        t->shift = (uint8_t)(sh - 1);
        t->bias = (uint16_t)c;
    }
}
typedef struct {
    int16_t F[(NF + 5) * SB];
    double G[(NF + 1) * (NF + 1) + 8], A[NF * NF], L[NF * NF], X[NF * NF];
} fitmem;
typedef struct {
    int32_t A[32][128], At[128][32];
    uint8_t C[32][128], Ct[128][32], Vt[128][32], Rt[128][32];
} decmem;
typedef struct {
    int (*encode)(const uint8_t *, int, uint8_t *, size_t, size_t *);
    int (*decode)(const uint8_t *, size_t, uint8_t *, int);
    const char *name;
} kernels;
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define FN(x) CAT(x, ISA)
#define ISA _base
#define LEVEL 0
#include "fz3d_impl.h"
#ifdef FZ_X86
#if defined(__clang__)
#define W512
#define PUSH(t) _Pragma(STR(clang attribute push(__attribute__((target(t))), apply_to = function)))
#define POP _Pragma("clang attribute pop")
#else
#define W512 ",prefer-vector-width=512"
#define PUSH(t) _Pragma("GCC push_options") _Pragma(STR(GCC target(t)))
#define POP _Pragma("GCC pop_options")
#endif
#define STR(x) #x
#define ISA _avx2
#define LEVEL 2
PUSH("avx2,bmi,bmi2,popcnt")
#include "fz3d_impl.h"
POP
#define ISA _avx512
#define LEVEL 3
    PUSH("avx2,bmi,bmi2,popcnt,avx512f,avx512bw,avx512vl,avx512dq" W512)
#include "fz3d_impl.h"
        POP
#define ISA _avx512vnni
#define LEVEL 4
    PUSH("avx2,bmi,bmi2,popcnt,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx512vbmi" W512)
#include "fz3d_impl.h"
        POP
#endif
#ifdef FZ_NEON
#define ISA _neon
#define LEVEL 1
#include "fz3d_impl.h"
#endif
    static const kernels sets[] = {
        {encode_base, decode_base, "c"},
#ifdef FZ_X86
        {encode_avx2, decode_avx2, "avx2"},
        {encode_avx512, decode_avx512, "avx512"},
        {encode_avx512vnni, decode_avx512vnni, "avx512vnni"},
#endif
#ifdef FZ_NEON
        {encode_neon, decode_neon, "neon"},
#endif
};
static int usable(int i) {
#ifdef FZ_X86
    __builtin_cpu_init();
    if (i >= 1 && !(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi") && __builtin_cpu_supports("bmi2") &&
                    __builtin_cpu_supports("popcnt")))
        return 0;
    if (i >= 2 && !(__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                    __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq")))
        return 0;
    if (i >= 3 && !(__builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi"))) return 0;
#endif
    return i >= 0;
}
static int chosen = -1;
static const kernels *pick(void) {
    int c = __atomic_load_n(&chosen, __ATOMIC_RELAXED);
    if (c < 0) {
        c = (int)(sizeof sets / sizeof *sets) - 1;
        while (c && !usable(c)) c--;
        __atomic_store_n(&chosen, c, __ATOMIC_RELAXED);
    }
    return &sets[c];
}
const char *fz3d_kernels(void) { return pick()->name; }
int fz3d_use_kernels(const char *name) {
    if (!name) {
        __atomic_store_n(&chosen, -1, __ATOMIC_RELAXED);
        return 0;
    }
    for (int i = 0; i < (int)(sizeof sets / sizeof *sets); i++)
        if (!strcmp(name, sets[i].name) && usable(i)) {
            __atomic_store_n(&chosen, i, __ATOMIC_RELAXED);
            return 0;
        }
    return -1;
}
enum { RAW = 0x80 };
int fz3d_encode(const uint8_t *src, int edge, uint8_t *out, size_t cap, size_t *size) {
    if (!src || !out || !size || (edge != 64 && edge != 128) || cap < fz3d_bound(edge)) return -1;
    const size_t n = (size_t)edge * edge * edge;
    const int rc = pick()->encode(src, edge, out, cap, size);
    if (rc) return rc;
    if (*size > n + 4) {
        out[0] = 'F';
        out[1] = 'Z';
        out[2] = 2;
        out[3] = (uint8_t)(RAW | (edge == 64 ? 6 : 7));
        memcpy(out + 4, src, n);
        *size = n + 4;
    }
    return 0;
}
int fz3d_decode(const uint8_t *in, size_t size, uint8_t *dst, int edge) {
    if (!in || !dst || (edge != 64 && edge != 128) || size < 5 || in[0] != 'F' || in[1] != 'Z' || in[2] != 2 ||
        (in[3] & 0x7f) != (edge == 64 ? 6 : 7))
        return -1;
    if (in[3] & RAW) {
        const size_t n = (size_t)edge * edge * edge;
        if (size != n + 4) return -1;
        memcpy(dst, in + 4, n);
        return 0;
    }
    return pick()->decode(in, size, dst, edge);
}
#endif /* MSVC */
