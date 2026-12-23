/* fz3d kernels, included by fz3d.c once per instruction set. LEVEL: 0 plain C, 1 NEON, 2 AVX2, 3 AVX-512, 4 AVX-512
 * with VNNI and VBMI. */
#define dot FN(dot)
#define solve FN(solve)
#define row_pred FN(row_pred)
#define row_act FN(row_act)
#define gram_block FN(gram_block)
#define fit FN(fit)
#define predict_all FN(predict_all)
#define load16 FN(load16)
#define encode FN(encode)
#define decode FN(decode)
#define vd8 FN(vd8)
#define vf16 FN(vf16)
#define V FN(V)
#define Vcount FN(Vcount)
#define B16 FN(B16)
#define Vld32 FN(Vld32)
#define Vst32 FN(Vst32)
#define Vld8 FN(Vld8)
#define Vst8 FN(Vst8)
#define Vmask FN(Vmask)
#define Vmac3 FN(Vmac3)
#define Vlookup FN(Vlookup)
#define Vexpand FN(Vexpand)
#define Vtranspose FN(Vtranspose)
#define Btranspose FN(Btranspose)
/* vectors of VW 32-bit lanes for the decoder's inner loop (AVX2 and NEON; AVX-512 has its own loop) */
#if LEVEL == 2
#define VW 8
typedef __m256i V;
typedef __m128i Vcount;
typedef __m128i B16;
INLINE V Vld32(const void *p) { return _mm256_loadu_si256((const __m256i *)p); }
INLINE void Vst32(void *p, V v) { _mm256_storeu_si256((__m256i *)p, v); }
INLINE V Vld8(const uint8_t *p) { return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)p)); }
INLINE void Vst8(uint8_t *p, V v) {
    const __m128i a = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    _mm_storel_epi64((__m128i *)p, _mm_packus_epi16(a, a));
}
#define Vset(a) _mm256_set1_epi32((int)(a))
#define Vadd _mm256_add_epi32
#define Vsub _mm256_sub_epi32
#define Vmul _mm256_mullo_epi32
#define Vand _mm256_and_si256
#define Vor _mm256_or_si256
#define Vxor _mm256_xor_si256
#define Vmin _mm256_min_epi32
#define Vmax _mm256_max_epi32
#define Vabs _mm256_abs_epi32
#define Vgt _mm256_cmpgt_epi32
#define Vsll _mm256_slli_epi32
#define Vsrl _mm256_srli_epi32
#define Vsra _mm256_srai_epi32
#define Vcnt _mm_cvtsi32_si128
#define Vsrlv _mm256_srl_epi32
#define Vsel(m, a, b) _mm256_blendv_epi8(b, a, m)
#define Vbits(m) ((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(m)))
INLINE V Vmask(uint32_t b) {
    const V k = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    return _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)b), k), k);
}
/* values are 0..255 and weights 16-bit, so 16-bit multiplies do */
INLINE V Vmac3(V a, V wa, V b, V wb, V c, V wc) {
    return _mm256_add_epi32(_mm256_madd_epi16(_mm256_or_si256(a, _mm256_slli_epi32(b, 16)),
                                              _mm256_blend_epi16(wa, _mm256_slli_epi32(wb, 16), 0xAA)),
                            _mm256_madd_epi16(c, wc));
}
INLINE V Vlookup(const uint32_t *T, const uint32_t *L, V l, V rest) {
    uint64_t a[4], b[4];
    _mm256_storeu_si256((__m256i *)a, l);
    _mm256_storeu_si256((__m256i *)b, rest);
    __m128i r[2];
    for (int i = 0; i < 2; i++)
        r[i] = _mm_unpacklo_epi64(
            _mm_insert_epi32(_mm_cvtsi32_si128((int)T[L[(uint32_t)a[2 * i]] + (uint32_t)b[2 * i]]),
                             (int)T[L[a[2 * i] >> 32] + (b[2 * i] >> 32)], 1),
            _mm_insert_epi32(_mm_cvtsi32_si128((int)T[L[(uint32_t)a[2 * i + 1]] + (uint32_t)b[2 * i + 1]]),
                             (int)T[L[a[2 * i + 1] >> 32] + (b[2 * i + 1] >> 32)], 1));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(r[0]), r[1], 1);
}
/* the next words, one for each set lane in order */
INLINE V Vexpand(const uint8_t *w, unsigned bits) {
    return _mm256_permutevar8x32_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)w)),
                                       _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)expand8[bits])));
}
INLINE void Vtranspose(V a[8]) {
    V u[8];
    for (int i = 0; i < 8; i += 2)
        u[i] = _mm256_unpacklo_epi32(a[i], a[i + 1]), u[i + 1] = _mm256_unpackhi_epi32(a[i], a[i + 1]);
    for (int i = 0; i < 8; i += 4)
        a[i] = _mm256_unpacklo_epi64(u[i], u[i + 2]), a[i + 1] = _mm256_unpackhi_epi64(u[i], u[i + 2]),
        a[i + 2] = _mm256_unpacklo_epi64(u[i + 1], u[i + 3]), a[i + 3] = _mm256_unpackhi_epi64(u[i + 1], u[i + 3]);
    for (int i = 0; i < 4; i++)
        u[i] = _mm256_permute2x128_si256(a[i], a[i + 4], 0x20),
        u[i + 4] = _mm256_permute2x128_si256(a[i], a[i + 4], 0x31);
    for (int i = 0; i < 8; i++) a[i] = u[i];
}
#define Bld(p) _mm_loadu_si128((const __m128i *)(p))
#define Bst(p, v) _mm_storeu_si128((__m128i *)(p), v)
#define Bst16(p, v) _mm256_storeu_si256((__m256i *)(p), _mm256_cvtepu8_epi16(v))
#define Blo _mm_unpacklo_epi8
#define Bhi _mm_unpackhi_epi8
#elif LEVEL == 1
#define VW 4
typedef int32x4_t V;
typedef int32x4_t Vcount;
typedef uint8x16_t B16;
INLINE V Vld32(const void *p) { return vreinterpretq_s32_u8(vld1q_u8((const uint8_t *)p)); }
INLINE void Vst32(void *p, V v) { vst1q_u8((uint8_t *)p, vreinterpretq_u8_s32(v)); }
INLINE V Vld8(const uint8_t *p) {
    uint32_t u;
    memcpy(&u, p, 4);
    return vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(u)))));
}
INLINE void Vst8(uint8_t *p, V v) {
    const uint16x4_t a = vmovn_u32(vreinterpretq_u32_s32(v));
    const uint32_t u = vget_lane_u32(vreinterpret_u32_u8(vmovn_u16(vcombine_u16(a, a))), 0);
    memcpy(p, &u, 4);
}
#define Vset(a) vdupq_n_s32((int32_t)(a))
#define Vadd vaddq_s32
#define Vsub vsubq_s32
#define Vmul vmulq_s32
#define Vand vandq_s32
#define Vor vorrq_s32
#define Vxor veorq_s32
#define Vmin vminq_s32
#define Vmax vmaxq_s32
#define Vabs vabsq_s32
#define Vgt(a, b) vreinterpretq_s32_u32(vcgtq_s32(a, b))
#define Vsll(a, n) vshlq_n_s32(a, n)
#define Vsrl(a, n) vreinterpretq_s32_u32(vshrq_n_u32(vreinterpretq_u32_s32(a), n))
#define Vsra(a, n) vshrq_n_s32(a, n)
#define Vcnt(n) vdupq_n_s32(-(int32_t)(n))
#define Vsrlv(a, c) vshlq_s32(a, c) /* a is never negative here */
#define Vsel(m, a, b) vbslq_s32(vreinterpretq_u32_s32(m), a, b)
INLINE unsigned Vbits(V m) {
    static const uint32_t k[4] = {1, 2, 4, 8};
    return vaddvq_u32(vandq_u32(vreinterpretq_u32_s32(m), vld1q_u32(k)));
}
INLINE V Vmask(uint32_t b) {
    static const uint32_t k[4] = {1, 2, 4, 8};
    return vreinterpretq_s32_u32(vtstq_u32(vdupq_n_u32(b), vld1q_u32(k)));
}
INLINE V Vmac3(V a, V wa, V b, V wb, V c, V wc) { return vmlaq_s32(vmlaq_s32(vmulq_s32(a, wa), b, wb), c, wc); }
INLINE V Vlookup(const uint32_t *T, const uint32_t *L, V l, V rest) {
    const uint64x2_t a = vreinterpretq_u64_s32(l), b = vreinterpretq_u64_s32(rest);
    const uint64_t a0 = vgetq_lane_u64(a, 0), a1 = vgetq_lane_u64(a, 1), b0 = vgetq_lane_u64(b, 0),
                   b1 = vgetq_lane_u64(b, 1);
    uint32x4_t r = vld1q_dup_u32(&T[L[(uint32_t)a0] + (uint32_t)b0]);
    r = vld1q_lane_u32(&T[L[a0 >> 32] + (b0 >> 32)], r, 1);
    r = vld1q_lane_u32(&T[L[(uint32_t)a1] + (uint32_t)b1], r, 2);
    r = vld1q_lane_u32(&T[L[a1 >> 32] + (b1 >> 32)], r, 3);
    return vreinterpretq_s32_u32(r);
}
INLINE V Vexpand(const uint8_t *w, unsigned bits) {
    return vreinterpretq_s32_u8(vqtbl1q_u8(vcombine_u8(vld1_u8(w), vdup_n_u8(0)), vld1q_u8(expand4[bits])));
}
INLINE void Vtranspose(V a[4]) {
    const int32x4x2_t p = vtrnq_s32(a[0], a[1]), q = vtrnq_s32(a[2], a[3]);
    a[0] = vcombine_s32(vget_low_s32(p.val[0]), vget_low_s32(q.val[0]));
    a[1] = vcombine_s32(vget_low_s32(p.val[1]), vget_low_s32(q.val[1]));
    a[2] = vcombine_s32(vget_high_s32(p.val[0]), vget_high_s32(q.val[0]));
    a[3] = vcombine_s32(vget_high_s32(p.val[1]), vget_high_s32(q.val[1]));
}
#define Bld(p) vld1q_u8((const uint8_t *)(p))
#define Bst(p, v) vst1q_u8((uint8_t *)(p), v)
#define Bst16(p, v) (vst1q_u16((p), vmovl_u8(vget_low_u8(v))), vst1q_u16((p) + 8, vmovl_high_u8(v)))
#define Blo vzip1q_u8
#define Bhi vzip2q_u8
#endif
#if LEVEL == 1 || LEVEL == 2
INLINE void Btranspose(B16 c[16]) {
    for (int r = 0; r < 4; r++) {
        B16 d[16];
        for (int i = 0; i < 8; i++) d[2 * i] = Blo(c[i], c[i + 8]), d[2 * i + 1] = Bhi(c[i], c[i + 8]);
        for (int i = 0; i < 16; i++) c[i] = d[i];
    }
}
#endif
#if LEVEL == 4
#define MADD(s, a, b) _mm512_dpwssd_epi32(s, a, b)
#elif LEVEL == 3
#define MADD(s, a, b) _mm512_add_epi32(s, _mm512_madd_epi16(a, b))
#endif
static void row_pred(const plane *p, int z, int y, const taps *tp, int32_t bias, int32_t *restrict A) {
    const uint16_t *v = p->v + AT(p, z, y, 0);
    const int e = p->e, np = tp->n;
    const int16_t *w = tp->w;
    const ptrdiff_t *o = tp->o;
#if LEVEL >= 3
    {
        __m512i lo[4], hi[4];
        const int nb = e / 32;
        for (int b0 = 0; b0 < nb; b0 += 2) {
            __m512i s[4];
            for (int i = 0; i < 4; i++) s[i] = _mm512_set1_epi32(bias);
            const uint16_t *q = v + 32 * b0;
            for (int k = 0; k < np; k++) {
                int32_t ww;
                memcpy(&ww, w + 2 * k, 4);
                const __m512i W = _mm512_set1_epi32(ww);
                const uint16_t *u = q + o[k];
                s[0] = MADD(s[0], W, _mm512_loadu_si512(u));
                s[1] = MADD(s[1], W, _mm512_loadu_si512(u + 1));
                s[2] = MADD(s[2], W, _mm512_loadu_si512(u + 32));
                s[3] = MADD(s[3], W, _mm512_loadu_si512(u + 33));
            }
            lo[0] = _mm512_unpacklo_epi32(s[0], s[1]);
            hi[0] = _mm512_unpackhi_epi32(s[0], s[1]);
            lo[1] = _mm512_unpacklo_epi32(s[2], s[3]);
            hi[1] = _mm512_unpackhi_epi32(s[2], s[3]);
            const __m512i i0 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11),
                          i1 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
            for (int h = 0; h < 2; h++) {
                _mm512_storeu_si512(A + 32 * (b0 + h), _mm512_permutex2var_epi64(lo[h], i0, hi[h]));
                _mm512_storeu_si512(A + 32 * (b0 + h) + 16, _mm512_permutex2var_epi64(lo[h], i1, hi[h]));
            }
        }
    }
#elif LEVEL == 2
    for (int b = 0; b < e; b += 32) {
        const uint16_t *q = v + b;
        __m256i s0 = _mm256_set1_epi32(bias), s1 = s0, s2 = s0,
                s3 = s0; /* s0, s1: even and odd x of the first sixteen */
        for (int k = 0; k < np; k++) {
            int32_t ww;
            memcpy(&ww, w + 2 * k, 4);
            const __m256i W = _mm256_set1_epi32(ww);
            const uint16_t *u = q + o[k];
            s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(W, _mm256_loadu_si256((const __m256i *)u)));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(W, _mm256_loadu_si256((const __m256i *)(u + 1))));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(W, _mm256_loadu_si256((const __m256i *)(u + 16))));
            s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(W, _mm256_loadu_si256((const __m256i *)(u + 17))));
        }
        const __m256i l0 = _mm256_unpacklo_epi32(s0, s1), h0 = _mm256_unpackhi_epi32(s0, s1),
                      l1 = _mm256_unpacklo_epi32(s2, s3), h1 = _mm256_unpackhi_epi32(s2, s3);
        _mm256_storeu_si256((__m256i *)(A + b), _mm256_permute2x128_si256(l0, h0, 0x20));
        _mm256_storeu_si256((__m256i *)(A + b + 8), _mm256_permute2x128_si256(l0, h0, 0x31));
        _mm256_storeu_si256((__m256i *)(A + b + 16), _mm256_permute2x128_si256(l1, h1, 0x20));
        _mm256_storeu_si256((__m256i *)(A + b + 24), _mm256_permute2x128_si256(l1, h1, 0x31));
    }
#elif LEVEL == 1
    for (int b = 0; b < e; b += 32) {
        const int16_t *q = (const int16_t *)(v + b);
        int32x4_t s[8];
        for (int i = 0; i < 8; i++) s[i] = vdupq_n_s32(bias);
        for (int k = 0; k < np; k++) {
            const int16x4_t W = vreinterpret_s16_s32(vld1_dup_s32((const int32_t *)(const void *)(w + 2 * k)));
            const int16_t *u = q + o[k];
            for (int i = 0; i < 4; i++) {
                const int16x8_t a = vld1q_s16(u + 8 * i), c = vld1q_s16(u + 8 * i + 1);
                s[2 * i] = vmlal_lane_s16(vmlal_lane_s16(s[2 * i], vget_low_s16(a), W, 0), vget_low_s16(c), W, 1);
                s[2 * i + 1] = vmlal_high_lane_s16(vmlal_high_lane_s16(s[2 * i + 1], a, W, 0), c, W, 1);
            }
        }
        for (int i = 0; i < 8; i++) vst1q_s32(A + b + 4 * i, s[i]);
    }
#else
    for (int x = 0; x < e; x++) {
        int32_t s = bias;
        for (int k = 0; k < np; k++) s += w[2 * k] * v[x + o[k]] + w[2 * k + 1] * v[x + o[k] + 1];
        A[x] = s;
    }
#endif
}
/* noise level around a voxel, from finished rows; the coder adds the two voxels to the left */
static void row_act(const plane *p, int z, int y, uint16_t *restrict a) {
    const uint8_t *r = p->r + AT(p, z, y, 0);
    const ptrdiff_t Y = p->rp, Z = p->sp;
    const int e = p->e;
    for (int x = 0; x < e; x++)
        a[x] = 2 * r[x - Y] + 2 * r[x - Z] + r[x - Y - 1] + r[x - Y + 1] + r[x - Z - 1] + r[x - Z + 1] + r[x - Z - Y] +
               r[x - Z + Y] + r[x - 2 * Y] + r[x - 2 * Z];
}
/* sums in a fixed order of eight lanes, so every instruction set gives the same bits */
typedef double vd8 __attribute__((vector_size(64)));
typedef float vf16 __attribute__((vector_size(64)));
INLINE double dot(const double *a, const double *b, int n) {
    vd8 s = {0};
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        vd8 x, y;
        memcpy(&x, a + i, 64);
        memcpy(&y, b + i, 64);
        s += x * y;
    }
    double t = ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]));
    for (; i < n; i++) t += a[i] * b[i];
    return t;
}
/* Cholesky: A (lower triangle) becomes L, B the solution */
static void solve(double *restrict A, double *restrict B, int n) {
    for (int j = 0; j < n; j++) {
        double *J = A + (size_t)j * n;
        double d = J[j] * (1 + 1e-7) + 1e-3 - dot(J, J, j);
        if (d < 1e-9) d = 1e-9;
        d = sqrt(d);
        J[j] = d;
        const double q = 1 / d;
        for (int i = j + 1; i < n; i++) {
            double *I = A + (size_t)i * n;
            I[j] = (I[j] - dot(I, J, j)) * q;
        }
    }
    for (int i = 0; i < n; i++) B[i] = (B[i] - dot(A + (size_t)i * n, B, i)) / A[(size_t)i * n + i];
    for (int i = n - 1; i >= 0; i--) {
        const double *I = A + (size_t)i * n;
        const double b = B[i] /= I[i];
        for (int k = 0; k < i; k++) B[k] -= I[k] * b;
    }
}
/* G[a][b] = sum over the block of F[a]*F[b], b <= a. |F| <= 4095, so 32-bit lanes cannot overflow. */
static void gram_block(const int16_t *F, int n, double *G) {
#if LEVEL >= 3
    {
        for (int a = 0; a <= n; a++) {
            const int16_t *fa = F + (size_t)a * SB;
            double *g = G + (size_t)a * (n + 1);
            for (int b = 0; b <= a; b += 4) {
                const int16_t *f = F + (size_t)b * SB;
                __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0;
                for (int j = 0; j < SB; j += 32) {
                    const __m512i v = _mm512_loadu_si512(fa + j);
                    s0 = MADD(s0, v, _mm512_loadu_si512(f + j));
                    s1 = MADD(s1, v, _mm512_loadu_si512(f + SB + j));
                    s2 = MADD(s2, v, _mm512_loadu_si512(f + 2 * SB + j));
                    s3 = MADD(s3, v, _mm512_loadu_si512(f + 3 * SB + j));
                }
                /* widen before the horizontal sums */
                const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(s0, s1), _mm512_unpackhi_epi32(s0, s1)),
                              t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(s2, s3), _mm512_unpackhi_epi32(s2, s3));
                const __m512i u = _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1),
                                                   _mm512_unpackhi_epi64(t0, t1)); /* four lanes of (s0 s1 s2 s3) */
                const __m512i w0 = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(u)),
                              w1 = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(u, 1)), w = _mm512_add_epi64(w0, w1);
                const __m256i l = _mm256_add_epi64(_mm512_castsi512_si256(w), _mm512_extracti64x4_epi64(w, 1));
                _mm256_storeu_pd(g + b, _mm256_add_pd(_mm256_loadu_pd(g + b), _mm256_cvtepi64_pd(l)));
            }
        }
    }
#elif LEVEL == 2
    for (int a = 0; a <= n; a++) {
        const int16_t *fa = F + (size_t)a * SB;
        double *g = G + (size_t)a * (n + 1);
        for (int b = 0; b <= a; b += 4) {
            const int16_t *f = F + (size_t)b * SB;
            __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
            for (int j = 0; j < SB; j += 16) {
                const __m256i v = _mm256_load_si256((const __m256i *)(fa + j));
                s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(v, _mm256_load_si256((const __m256i *)(f + j))));
                s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(v, _mm256_load_si256((const __m256i *)(f + SB + j))));
                s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(v, _mm256_load_si256((const __m256i *)(f + 2 * SB + j))));
                s3 = _mm256_add_epi32(s3, _mm256_madd_epi16(v, _mm256_load_si256((const __m256i *)(f + 3 * SB + j))));
            }
            /* halve before adding pairs: the lanes hold up to 2^30 */
            const __m256i x[4] = {s0, s1, s2, s3};
            for (int k = 0; k < 4; k++) {
                int32_t t[8];
                _mm256_storeu_si256((__m256i *)t, x[k]);
                int64_t s = 0;
                for (int i = 0; i < 8; i++) s += t[i];
                g[b + k] += (double)s;
            }
        }
    }
#elif LEVEL == 1
    for (int a = 0; a <= n; a++) {
        const int16_t *fa = F + (size_t)a * SB;
        double *g = G + (size_t)a * (n + 1);
        for (int b = 0; b <= a; b++) {
            const int16_t *f = F + (size_t)b * SB;
            int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
            for (int j = 0; j < SB; j += 16) {
                const int16x8_t x = vld1q_s16(fa + j), y = vld1q_s16(f + j), u = vld1q_s16(fa + j + 8),
                                v = vld1q_s16(f + j + 8);
                s0 = vmlal_s16(s0, vget_low_s16(x), vget_low_s16(y));
                s1 = vmlal_high_s16(s1, x, y);
                s2 = vmlal_s16(s2, vget_low_s16(u), vget_low_s16(v));
                s3 = vmlal_high_s16(s3, u, v);
            }
            g[b] += (double)(vaddlvq_s32(s0) + vaddlvq_s32(s1) + vaddlvq_s32(s2) + vaddlvq_s32(s3));
        }
    }
#else
    for (int a = 0; a <= n; a++)
        for (int b = 0; b <= a; b++) {
            int64_t s = 0;
            const int16_t *x = F + (size_t)a * SB, *y = F + (size_t)b * SB;
            for (int j = 0; j < SB; j++) s += (int32_t)x[j] * y[j];
            G[(size_t)a * (n + 1) + b] += (double)s;
        }
#endif
}
/* least squares on whole rows, every step-th one; wt = integer weight per noise class (0..32), cls NULL: all 16 */
static void fit(const plane *p, const uint8_t *occ, const uint8_t *cls, const int16_t *wt, int z0, int z1, int step,
                int first, int prune, params *out, fitmem *m_) {
    const int e = p->e, np = first ? 4 * RA : NP, nt = 2 * np + 3, n = nt + 1;
    ptrdiff_t o[NP];
    pair_offsets(p, o);
    ptrdiff_t of[NF];
    for (int k = 0; k < np; k++) of[2 * k] = o[k], of[2 * k + 1] = o[k] + 1;
    for (int k = 0; k < 3; k++) of[2 * np + k] = -1 - k;
    int16_t *F = m_->F;
    double *G = m_->G, *A = m_->A, B[NF];
    memset(G, 0, sizeof m_->G);
    /* gram_block works on four columns at a time and may run past the last one, which must then add nothing */
    memset(F + (size_t)(n + 1) * SB, 0, 2 * (size_t)4 * SB);
    int m = 0;
    for (int z = z0; z < z1; z++)
        for (int y = (step - (z * 5) % step) % step; y < e; y += step) {
            const size_t i = ((size_t)z * e + y) * e;
            const uint16_t *v = p->v + AT(p, z, y, 0), *c = v + (first ? -p->rp : -p->sp);
            int16_t w[128];
            int any = 0;
            if (cls)
                for (int x = 0; x < e; x++) w[x] = occ[i + x] ? wt[cls[i + x]] : 0;
            else
                for (int x = 0; x < e; x++) w[x] = occ[i + x] ? 16 : 0;
            for (int x = 0; x < e; x++) any |= w[x];
            if (!any) continue;
#define COL(k, expr)                                                                                                   \
    {                                                                                                                  \
        int16_t *f = F + (size_t)(k) * SB + m;                                                                         \
        for (int x = 0; x < e; x++) {                                                                                  \
            int q = (expr) * w[x];                                                                                     \
            f[x] = (int16_t)(q > 4095 ? 4095 : q < -4095 ? -4095 : q);                                                 \
        }                                                                                                              \
    }
            for (int k = 0; k < nt; k++) {
                const uint16_t *u = v + of[k];
                COL(k, u[x] - c[x])
            }
            COL(nt, 8) COL(n, v[x] - c[x]) m += e;
            if (m == SB) gram_block(F, n, G), m = 0;
        }
    if (m) {
        for (int k = 0; k <= n; k++) memset(F + (size_t)k * SB + m, 0, 2 * (size_t)(SB - m));
        gram_block(F, n, G);
    }
    for (int a = 0; a < n; a++) {
        for (int b = 0; b <= a; b++) A[(size_t)a * n + b] = G[(size_t)a * (n + 1) + b];
        A[(size_t)a * n + a] += 1;
        B[a] = G[(size_t)n * (n + 1) + a];
    }
    if (!first) out->keep = (1ull << NP) - 1;
    if (!first && prune) { /* backward elimination in one step: error added by removing a pair is b' (A^-1)_SS^-1 b */
        double *L = m_->L, *X = m_->X;
        memcpy(L, A, sizeof(double) * n * n);
        double B0[NF], sa[NP] = {0}, sc2[NP] = {0}, sd[NP] = {0};
        memcpy(B0, B, sizeof B0);
        solve(L, B, n);
        for (int i = 0; i < n; i++) {
            double *restrict xi = X + (size_t)i * n;
            memset(xi, 0, sizeof(double) * n);
            xi[i] = 1; /* X = L^-1, row by row */
            for (int k = 0; k < i; k++) {
                const double l = L[(size_t)i * n + k];
                const double *xk = X + (size_t)k * n;
                for (int c = 0; c <= k; c++) xi[c] -= l * xk[c];
            }
            const double q = 1 / L[(size_t)i * n + i];
            for (int c = 0; c <= i; c++) xi[c] *= q;
            for (int k = 0; k < NP; k++) {
                const double u = xi[2 * k], v = xi[2 * k + 1];
                sa[k] += u * u;
                sc2[k] += u * v;
                sd[k] += v * v;
            }
        }
        double score[NP];
        for (int k = 0; k < NP; k++) {
            const double a = sa[k], c = sc2[k], d = sd[k], b0 = B[2 * k], b1 = B[2 * k + 1];
            score[k] = (b0 * b0 * d - 2 * b0 * b1 * c + b1 * b1 * a) / (a * d - c * c + 1e-300);
        }
        for (int k = 0; k < NP; k++)
            if (o[k] == -(ptrdiff_t)p->sp - 1 || o[k] + 1 == -(ptrdiff_t)p->sp - 1 || o[k] == -(ptrdiff_t)p->sp ||
                o[k] + 1 == -(ptrdiff_t)p->sp)
                score[k] = 1e300;
        for (int c = 0; c < NP - KEEP; c++) {
            int m = 0;
            for (int k = 1; k < NP; k++)
                if (score[k] < score[m]) m = k;
            score[m] = 2e300;
            out->keep &= ~(1ull << m);
        }
        memcpy(B, B0, sizeof B0);
        for (int k = 0; k < NP; k++)
            if (!(out->keep >> k & 1))
                for (int i = 2 * k; i < 2 * k + 2; i++) {
                    for (int j = 0; j < i; j++) A[i * n + j] = 0;
                    for (int j = i + 1; j < n; j++) A[j * n + i] = 0;
                    A[i * n + i] = 1;
                    B[i] = 0;
                }
    }
    solve(A, B, n);
    /* back to plain weights: the centre voxel takes one minus the sum of the others */
    int16_t *w = out->w[!first];
    memset(w, 0, sizeof out->w[0]);
    double sum = 0;
    int ci = -1;
    long isum = 0;
    const double sc = (1 << FB);
    for (int k = 0; k < nt; k++) {
        sum += B[k];
        if (of[k] == (first ? -(ptrdiff_t)p->rp : -(ptrdiff_t)p->sp)) ci = k;
    }
    B[ci] += 1 - sum;
    for (int k = 0; k < nt; k++) {
        double q = rint(B[k] * sc / (1 << WS));
        q = q > 8000 >> WS ? 8000 >> WS : q < -(8000 >> WS) ? -(8000 >> WS) : q;
        int v = (int)q * (1 << WS);
        w[k < 2 * np ? k : 2 * NP + k - 2 * np] = (int16_t)v;
        isum += v;
    }
    w[ci] = (int16_t)(w[ci] + (1 << FB) - isum);
    double bb = B[nt] * 8 * sc / 64;
    bb = bb > 32000 ? 32000 : bb < -32000 ? -32000 : bb;
    out->bias[!first] = (int32_t)rint(bb) * 64;
}
static void predict_all(plane *p, const params *P, const uint8_t *occ, int32_t *pr) {
    const int e = p->e;
    taps tp[2];
    make_taps(p, P, tp);
    for (int z = 0; z < e; z++)
        for (int y = 0; y < e; y++) {
            int32_t *restrict A = pr + ((size_t)z * e + y) * e;
            const int16_t *w = P->w[z > 0] + 2 * NP;
            uint16_t *v = p->v + AT(p, z, y, 0);
            uint8_t *restrict r = p->r + AT(p, z, y, 0);
            const uint8_t *oc = occ + ((size_t)z * e + y) * e;
            row_pred(p, z, y, &tp[z > 0], P->bias[z > 0], A);
            /* the decoder starts a row with the first voxel of the row above; later rows see this row's own pad */
            const uint16_t own = v[-1], l = y ? v[-p->rp] : z ? p->v[AT(p, z - 1, 0, 0)] : 0;
            v[-1] = v[-2] = v[-3] = l;
            const int w0 = w[0], w1 = w[1], w2 = w[2];
            for (int x = 0; x < e; x++) A[x] += w0 * v[x - 1] + w1 * v[x - 2] + w2 * v[x - 3];
            v[-1] = v[-2] = v[-3] = own;
            for (int x = 0; x < e; x++) {
                int d = (v[x] << FB) - A[x];
                d = (d < 0 ? -d : d) >> 9;
                d = d > 255 ? 255 : d;
                r[x] = (uint8_t)(oc[x] ? d : 0);
            }
        }
}
static int encode(const uint8_t *src, int e, uint8_t *out, size_t cap, size_t *size) {
    (void)cap;
    const size_t n = (size_t)e * e * e;
    const int nb = e / 4;
    const size_t blocks = (size_t)nb * nb * nb;
    cost_init();
    plane p = {0};
    uint8_t *occ = malloc(n), *zero = malloc(blocks), *cls = malloc(n), *esc = malloc(n);
    int32_t *pr = malloc(n * 4);
    uint16_t *act = malloc(n * 2), *code = malloc(n * 2), *words = malloc(n * 4 + 1024);
    esym *es = malloc(sizeof(esym) * NTAB * (2 * DW + 2));
    fitmem *fm = aligned_alloc(64, (sizeof(fitmem) + 63) / 64 * 64);
    uint32_t (*hh)[2 * DW + 2] = calloc(NTAB, sizeof *hh);
    int rc = -1;
    if (!fm || !hh || !plane_new(&p, e) || !occ || !zero || !pr || !cls || !act || !code || !esc || !words || !es ||
        !cost_tab || !freq_tab)
        goto done;
    size_t nz = 0, no = 0;
    for (size_t b = 0; b < blocks; b++) {
        const int bz = (int)(b / nb / nb) * 4, by = (int)(b / nb % nb) * 4, bx = (int)(b % nb) * 4;
        uint32_t any = 0;
        for (int q = 0; q < 16; q++) {
            uint32_t u;
            memcpy(&u, src + ((size_t)(bz + q / 4) * e + by + q % 4) * e + bx, 4);
            any |= u;
        }
        zero[b] = !any;
        nz += !any;
        for (int q = 0; q < 16; q++) memset(occ + ((size_t)(bz + q / 4) * e + by + q % 4) * e + bx, any != 0, 4);
    }
    no = n - nz * 64;
    for (int z = 0; z < e; z++)
        for (int y = 0; y < e; y++) {
            row_begin(&p, z, y);
            uint16_t *restrict v = p.v + AT(&p, z, y, 0);
            const uint8_t *s = src + ((size_t)z * e + y) * e;
            for (int x = 0; x < e; x++) v[x] = s[x];
            row_end(&p, z, y);
        }
    bw b = {out, 0, 0};
    put(&b, 'F', 8);
    put(&b, 'Z', 8);
    put(&b, 2, 8);
    put(&b, e == 64 ? 6 : 7, 8);
    params P;
    memset(&P, 0, sizeof P);
    if (no) {
        int step = STRIDE;
        if (no < n / 2) step = (step + 1) / 2;
        if (no < n / 8) step = 1;
        if (e == 128) step = step * 3;
        if (step % 5 == 0) step++;
        fit(&p, occ, NULL, NULL, 0, 1, 1, 1, 0, &P, fm);
        fit(&p, occ, NULL, NULL, 1, e, no < n / 8 ? 1 : (step * 2 + 1) % 5 ? step * 2 + 1 : step * 2 + 2, 0, 0, &P, fm);
        for (int it = 0; it < 2; it++) {
            predict_all(&p, &P, occ, pr);
            uint32_t hist[4096];
            memset(hist, 0, sizeof hist);
            for (int z = 0; z < e; z++)
                for (int y = 0; y < e; y++) row_act(&p, z, y, act + ((size_t)z * e + y) * e);
            for (size_t i = 0; i < n; i++) hist[act[i] & 4095] += occ[i]; /* activity is at most 14*255 */
            {
                size_t cum = 0;
                int a = 0;
                while (a < 4095 && (cum += hist[a]) * FZ_K < no * (FZ_K - 1)) a++;
                int sh = 0;
                while (a * 5 / 4 >> sh > 120) sh++;
                P.sh = (uint8_t)sh;
            }
            const int sh = P.sh;
            memset(hist, 0, sizeof hist);
            for (int z = 0; z < e; z++)
                for (int y = 0; y < e; y++) {
                    const uint8_t *r = p.r + AT(&p, z, y, 0);
                    const size_t i = ((size_t)z * e + y) * e;
                    uint16_t *restrict q = act + i;
                    for (int x = 0; x < e; x++) q[x] = (uint16_t)level(q[x], 2 * r[x - 1] + r[x - 2], sh);
                }
            for (size_t i = 0; i < n; i++) hist[act[i]] += occ[i];
            size_t cum = 0;
            int k = 0;
            for (int a = 0; a < 128 && k < FZ_K - 1; a++) {
                cum += hist[a];
                while (k < FZ_K - 1 && cum * FZ_K >= no * (size_t)(k + 1)) P.th[k++] = (uint8_t)a;
            }
            while (k < FZ_K - 1) P.th[k++] = 127;
            uint8_t lut[128];
            make_lut(&P, lut);
            for (size_t i = 0; i < n; i++) cls[i] = lut[act[i]];
            if (it) break;
            double v[FZ_K] = {0}, c[FZ_K] = {0}, lo = 1e9, q[FZ_K];
            for (size_t i = 0; i < n; i += 3)
                if (occ[i]) {
                    const double d = src[i] - pr[i] * (1 / 4096.);
                    v[cls[i]] += d * d;
                    c[cls[i]]++;
                }
            int16_t wt[FZ_K];
            for (int i = 0; i < FZ_K; i++) {
                q[i] = c[i] ? sqrt(v[i] / c[i] + .03) : 1e9;
                if (q[i] < lo) lo = q[i];
            }
            for (int i = 0; i < FZ_K; i++) {
                double r = rint(32 * lo / q[i]);
                wt[i] = (int16_t)(r < 1 ? 1 : r);
            }
            fit(&p, occ, cls, wt, 1, e, step, 0, 1, &P, fm);
        }
    }
    put(&b, nz != 0, 1);
    if (nz) {
        put(&b, zero[0], 1);
        size_t i = 0;
        while (i < blocks) {
            size_t j = i;
            while (j < blocks && zero[j] == zero[i]) j++;
            rice(&b, (unsigned)(j - i - 1), 3);
            i = j;
        }
    }
    if (!no) {
        *size = b.n;
        rc = 0;
        goto done;
    }
    {
        /* code = table << 8 | symbol index */
        for (size_t r = 0; r < n; r += e) {
            const int32_t *restrict A = pr + r;
            const uint8_t *restrict s = src + r, *restrict c = cls + r;
            uint16_t *restrict q = code + r;
            for (int x = 0; x < e; x++) {
                int bs = (A[x] + 2048) >> FB;
                bs = bs < 0 ? 0 : bs;
                bs = bs > 255 ? 255 : bs;
                const int f = A[x] - (bs << FB), g = f >> 31;
                int h = ((f ^ g) - g) >> (FB - 1 - LHP);
                h = h > HP - 1 ? HP - 1 : h;
                int d = s[x] - bs;
                d = (d ^ g) - g;
                d += DW;
                d = ((d < 0) | (d > 2 * DW)) ? 2 * DW + 1 : d;
                q[x] = (uint16_t)((c[x] * HP + h) << 8 | d);
            }
        }
        for (size_t i = 0; i < n; i++) hh[code[i] >> 8][code[i] & 255] += occ[i];
        for (int k = 0; k < FZ_K; k++) {
            double v = 0, c = 0;
            for (int h = 0; h < HP; h++)
                for (int d = 0; d <= 2 * DW; d++) {
                    const uint32_t u = hh[k * HP + h][d];
                    const double t = d - DW - (2 * h + 1) / (4. * HP);
                    if (u) v += u * t * t, c += u;
                }
            if (!c && !hh[k * HP][2 * DW + 1]) {
                P.s[k] = k ? P.s[k - 1] : 0;
                P.g[k] = k ? P.g[k - 1] : 24;
                continue;
            }
            int gc = c ? (int)rint(6 * (log2(sqrt(v / c) + .02) + 4)) : NG - 1, g0 = gc - 12, g1 = gc + 3;
            if (g0 < 0) g0 = 0;
            if (g1 > NG - 1) g1 = NG - 1;
            if (g0 > g1) g0 = g1;
            float best = 1e30f;
            int a = 0, z = 2 * DW + 1;
            for (; a < 2 * DW + 1; a++) {
                uint32_t u = 0;
                for (int h = 0; h < HP; h++) u |= hh[k * HP + h][a];
                if (u) break;
            }
            while (z > a) {
                uint32_t u = 0;
                for (int h = 0; h < HP; h++) u |= hh[k * HP + h][z];
                if (u) break;
                z--;
            }
            static const int W16 = 16;
            const int m0 = a, m1 = a + (z - a + W16) / W16 * W16;
            float Hf[HP][2 * DW + 2 + 16];
            for (int h = 0; h < HP; h++)
                for (int d = m0; d < m1; d++) Hf[h][d - m0] = d <= z ? (float)(int)hh[k * HP + h][d] : 0;
            for (int s = 0; s < NSH; s++)
                for (int g = g0; g <= g1; g++) {
                    float L = 0;
                    for (int h = 0; h < HP; h++) {
                        const float *C = cost_tab[s * NG + g][h];
                        vf16 t = {0};
                        for (int d = m0; d < m1; d += 16) {
                            vf16 x, y;
                            memcpy(&x, Hf[h] + d - m0, 64);
                            memcpy(&y, C + d, 64);
                            t += x * y;
                        }
                        float u = 0;
                        for (int i = 0; i < 16; i++) u += t[i];
                        L += u;
                    }
                    if (L < best) best = L, P.s[k] = (uint8_t)s, P.g[k] = (uint8_t)g;
                }
        }
        put_params(&b, &P);
        for (int k = 0; k < NTAB; k++) {
            const uint16_t *f = freq_tab[P.s[k / HP] * NG + P.g[k / HP]][k % HP];
            uint32_t c = 0;
            for (int d = 0; d < 2 * DW + 1; d++)
                if (f[d]) esym_init(&es[(size_t)k * (2 * DW + 2) + d], c, f[d], 0), c += f[d];
            esym x;
            esym_init(&x, c, f[2 * DW + 1], 1);
            es[(size_t)k * (2 * DW + 2) + 2 * DW + 1] = x;
            for (int d = 0; d < 2 * DW + 1; d++)
                if (!f[d]) es[(size_t)k * (2 * DW + 2) + d] = x;
        }
        uint32_t S[2][32];
        for (int i = 0; i < 64; i++) S[i >> 5][i & 31] = LOW;
        size_t wn = 0, ne = 0;
        for (int t = (e - 1) * (DL + 1); t >= 0; t--) {
            int z0;
            const int nl = wave(t, e, &z0);
            if (nl <= 0) continue;
            size_t ri[32];
            for (int j = 0; j < nl; j++) ri[j] = ((size_t)(z0 + j) * e + t - DL * (z0 + j)) * e;
            for (int x = e - 1; x >= 0; x--) {
                uint32_t *Q = S[x & 1];
                for (int j = nl - 1; j >= 0; j--) {
                    const size_t i = ri[j] + x;
                    if (!occ[i]) continue;
                    const unsigned q = code[i];
                    const esym *y = &es[(size_t)(q >> 8) * (2 * DW + 2) + (q & 255)];
                    uint32_t s = Q[j];
                    if (__builtin_expect(y->esc, 0)) {
                        int32_t P1 = pr[i];
                        int bs, fl, h;
                        split(P1, &bs, &fl, &h);
                        const int d = src[i] - bs;
                        esc[ne++] = (uint8_t)(fl ? -d : d);
                    }
                    words[wn] = (uint16_t)s;
                    const int m = s >= y->max;
                    wn += m;
                    s >>= m * 16;
                    Q[j] = s + y->bias + (uint32_t)(((uint64_t)s * y->rcp) >> 32 >> y->shift) * y->cmpl;
                }
            }
        }
        uint8_t *q = out + b.n;
        put32(q, (uint32_t)ne);
        put32(q + 4, (uint32_t)wn);
        q += 8;
        const int ns = e == 64 ? 16 : 32;
        for (int h = 0; h < 2; h++)
            for (int i = 0; i < ns; i++) put32(q, S[h][i]), q += 4;
        for (size_t i = 0; i < ne; i++) *q++ = esc[ne - 1 - i];
        for (size_t i = 0; i < wn; i++) memcpy(q, &words[wn - 1 - i], 2), q += 2;
        *size = (size_t)(q - out);
        rc = 0;
    }
done:
    plane_free(&p);
    free(occ);
    free(zero);
    free(pr);
    free(cls);
    free(act);
    free(code);
    free(esc);
    free(words);
    free(es);
    free(fm);
    free(hh);
    return rc;
}
/* ---- decoder ---- */
#if LEVEL >= 3
/* sixteen table loads; hardware gathers are slow on many CPUs since their 2023 microcode */
static inline __attribute__((always_inline)) __m512i load16(const uint32_t *T, __m512i ix) {
    uint64_t q[8] __attribute__((aligned(64)));
    _mm512_store_si512(q, ix);
    __m128i r[4];
    for (int i = 0; i < 4; i++) {
        const uint64_t a = q[2 * i], b = q[2 * i + 1];
        r[i] = _mm_unpacklo_epi64(_mm_insert_epi32(_mm_cvtsi32_si128((int)T[(uint32_t)a]), (int)T[a >> 32], 1),
                                  _mm_insert_epi32(_mm_cvtsi32_si128((int)T[(uint32_t)b]), (int)T[b >> 32], 1));
    }
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_inserti128_si256(_mm256_castsi128_si256(r[0]), r[1], 1)),
                              _mm256_inserti128_si256(_mm256_castsi128_si256(r[2]), r[3], 1), 1);
}
#endif
static int decode(const uint8_t *in, size_t size, uint8_t *dst, int e) {
    br b = {in, size, 4, 0, 0};
    const int nb = e / 4;
    const size_t blocks = (size_t)nb * nb * nb;
    uint8_t *zero = calloc(blocks, 1);
    plane p = {0};
    uint32_t *T = NULL;
    uint8_t *pay = NULL;
    decmem *m_ = NULL;
    int rc = -1;
    size_t nz = 0;
    if (!zero) return -1;
    if (get(&b, 1)) {
        int cur = get(&b, 1);
        size_t i = 0;
        while (i < blocks) {
            size_t r = (size_t)unrice(&b, 3) + 1;
            if (b.bad || r > blocks - i) goto done;
            if (cur) memset(zero + i, 1, r), nz += r;
            i += r;
            cur ^= 1;
        }
    }
    if (nz == blocks) {
        memset(dst, 0, (size_t)e * e * e);
        rc = 0;
        goto done;
    }
    params P;
    if (get_params(&b, &P)) goto done;
    const uint8_t *q = in + b.i + (b.b != 0);
    const uint8_t *end = in + size;
    const int ns = e == 64 ? 16 : 32;
    if (end - q < 8 + 8 * ns) goto done;
    size_t ne = rd32(q), wn = rd32(q + 4);
    q += 8;
    uint32_t S[2][32] __attribute__((aligned(64)));
    memset(S, 0, sizeof S);
    for (int h = 0; h < 2; h++)
        for (int i = 0; i < ns; i++) S[h][i] = rd32(q), q += 4;
    if ((size_t)(end - q) < ne || (size_t)(end - q) - ne != 2 * wn) goto done;
    const uint8_t *esc = q, *esc_end = q + ne;
    q += ne;
    pay = malloc(2 * wn + 128);
    T = aligned_alloc(64, ((size_t)NTAB * 4 << TB) + 64);
    m_ = aligned_alloc(64, sizeof *m_);
    if (!pay || !m_ || !T || !plane_new(&p, e)) goto done;
    memcpy(pay, q, 2 * wn);
    memset(pay + 2 * wn, 0, 128);
    const uint8_t *w = pay, *wend = pay + 2 * wn;
    if (!tables_init()) goto done;
#if LEVEL == 1 || LEVEL == 2
    uint32_t ramp[8];
    for (int i = 0; i < 8; i++) ramp[i] = (uint32_t)i << 21;
#endif
    for (int k = 0; k < NTAB; k++) {
        const int id = P.s[k / HP] * NG + P.g[k / HP], h = k % HP;
        const uint16_t *f = freq_tab[id][h];
        uint32_t *t = T + ((size_t)k << TB);
        int at = 0;
        /* entry: d:8 | escape:1 | freq:12 (<<9) | slot-cum:11 (<<21); stores may run past a symbol, the next one
         * overwrites */
        for (int d = freq_span[id][h][0]; d <= 2 * DW + 1; d++) {
            if (d > freq_span[id][h][1]) d = 2 * DW + 1;
            const int n = f[d];
            if (!n) continue;
            const uint32_t en = (d == 2 * DW + 1 ? 256u : (uint32_t)(uint8_t)(d - DW)) | (uint32_t)n << 9;
#if LEVEL >= 3
            __m512i v = _mm512_add_epi32(
                _mm512_set1_epi32((int)en),
                _mm512_slli_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), 21));
            const __m512i st = _mm512_set1_epi32(16 << 21);
            for (int i = 0; i < n; i += 16) _mm512_storeu_si512(t + at + i, v), v = _mm512_add_epi32(v, st);
#elif LEVEL
            V v = Vadd(Vset(en), Vld32(ramp));
            const V st = Vset(VW << 21);
            for (int i = 0; i < n; i += VW) Vst32(t + at + i, v), v = Vadd(v, st);
#else
            for (int i = 0; i < n; i++) t[at + i] = en | (uint32_t)i << 21;
#endif
            at += n;
        }
    }
    taps tp[2];
    make_taps(&p, &P, tp);
    uint8_t lut[128] __attribute__((aligned(64)));
    make_lut(&P, lut);
    int32_t (*A)[128] = m_->A;
    uint8_t (*C)[128] = m_->C;
#if LEVEL
    int32_t (*At)[32] = m_->At;
    uint8_t (*Ct)[32] = m_->Ct, (*Vt)[32] = m_->Vt, (*Rt)[32] = m_->Rt;
#endif
#if LEVEL == 1 || LEVEL == 2
    uint32_t lutT[128];
    for (int i = 0; i < 128; i++) lutT[i] = (uint32_t)lut[i] << (TB + LHP);
#endif
    for (int t = 0; t <= (e - 1) * (DL + 1); t++) {
        int z0, nl = wave(t, e, &z0);
        if (nl <= 0) continue;
        uint16_t left[32] = {0};
        int16_t wr[3][32] = {{0}};
        uint32_t bm[32];
        const uint32_t all = nl == 32 ? ~0u : (1u << nl) - 1;
        (void)all; /* the plain C path does not need it */
        memset(bm, 0, sizeof bm);
        for (int j = 0; j < nl; j++) {
            const int z = z0 + j, y = t - DL * z;
            row_begin(&p, z, y);
            row_pred(&p, z, y, &tp[z > 0], P.bias[z > 0], A[j]);
            {
                uint16_t a[128];
                row_act(&p, z, y, a);
                for (int x = 0; x < e; x++) {
                    const int q = a[x] >> P.sh;
                    C[j][x] = (uint8_t)(q > 127 ? 127 : q);
                }
            }
            const uint16_t *v = p.v + AT(&p, z, y, 0);
            left[j] = y ? v[-p.rp] : z ? p.v[AT(&p, z - 1, 0, 0)] : 0;
            for (int k = 0; k < 3; k++) wr[k][j] = P.w[z > 0][2 * NP + k];
            const uint8_t *zb = zero + ((size_t)(z / 4) * nb + y / 4) * nb;
            if (nz)
                for (int x = 0; x < nb; x++) bm[x] |= (uint32_t)zb[x] << j;
        }
#if LEVEL >= 3
        {
            for (int j0 = 0; j0 < nl; j0 += 16)
                for (int x0 = 0; x0 < e; x0 += 16) { /* transposes */
                    __m512i a[16], u[16];
                    for (int i = 0; i < 16; i++) a[i] = _mm512_load_si512(A[j0 + i] + x0);
                    for (int i = 0; i < 16; i += 2)
                        u[i] = _mm512_unpacklo_epi32(a[i], a[i + 1]), u[i + 1] = _mm512_unpackhi_epi32(a[i], a[i + 1]);
                    for (int i = 0; i < 16; i += 4)
                        a[i] = _mm512_unpacklo_epi64(u[i], u[i + 2]), a[i + 1] = _mm512_unpackhi_epi64(u[i], u[i + 2]),
                        a[i + 2] = _mm512_unpacklo_epi64(u[i + 1], u[i + 3]),
                        a[i + 3] = _mm512_unpackhi_epi64(u[i + 1], u[i + 3]);
                    for (int i = 0; i < 4; i++) {
                        u[i] = _mm512_shuffle_i32x4(a[i], a[i + 4], 0x88);
                        u[i + 4] = _mm512_shuffle_i32x4(a[i], a[i + 4], 0xdd);
                        u[i + 8] = _mm512_shuffle_i32x4(a[i + 8], a[i + 12], 0x88);
                        u[i + 12] = _mm512_shuffle_i32x4(a[i + 8], a[i + 12], 0xdd);
                    }
                    for (int i = 0; i < 4; i++) {
                        _mm512_store_si512(At[x0 + i] + j0, _mm512_shuffle_i32x4(u[i], u[i + 8], 0x88));
                        _mm512_store_si512(At[x0 + i + 8] + j0, _mm512_shuffle_i32x4(u[i], u[i + 8], 0xdd));
                        _mm512_store_si512(At[x0 + i + 4] + j0, _mm512_shuffle_i32x4(u[i + 4], u[i + 12], 0x88));
                        _mm512_store_si512(At[x0 + i + 12] + j0, _mm512_shuffle_i32x4(u[i + 4], u[i + 12], 0xdd));
                    }
                    __m128i c[16], d[16];
                    for (int i = 0; i < 16; i++) c[i] = _mm_load_si128((const __m128i *)(C[j0 + i] + x0));
                    for (int r = 0; r < 4; r++) {
                        for (int i = 0; i < 8; i++)
                            d[2 * i] = _mm_unpacklo_epi8(c[i], c[i + 8]),
                                  d[2 * i + 1] = _mm_unpackhi_epi8(c[i], c[i + 8]);
                        memcpy(c, d, sizeof c);
                    }
                    for (int i = 0; i < 16; i++) _mm_store_si128((__m128i *)(Ct[x0 + i] + j0), c[i]);
                }
            const int nh = nl > 16 ? 2 : 1;
            __m512i e1[2], e2[2], v1[2], v2[2], v3[2], w12[2], w3[2], St[2][2];
            for (int h = 0; h < nh; h++) {
                const __m512i l = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(left + 16 * h)));
                v1[h] = v2[h] = v3[h] = l;
                e1[h] = e2[h] = _mm512_setzero_si512();
                w12[h] = _mm512_or_si512(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(wr[0] + 16 * h))),
                    _mm512_slli_epi32(_mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i *)(wr[1] + 16 * h))),
                                      16));
                w3[h] = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(wr[2] + 16 * h)));
                for (int k = 0; k < 2; k++) St[k][h] = _mm512_load_si512(S[k] + 16 * h);
            }
            const __m128i csh = _mm_cvtsi32_si128(P.sh);
#if LEVEL == 4
            const __m512i lut0 = _mm512_load_si512(lut), lut1 = _mm512_load_si512(lut + 64);
#else
            uint32_t lut32[128];
            for (int i = 0; i < 128; i++) lut32[i] = lut[i];
#endif
            const __m512i kr = _mm512_set1_epi32(2048), k255 = _mm512_set1_epi32(255), kz = _mm512_setzero_si512(),
                          kh = _mm512_set1_epi32(HP - 1), ktb = _mm512_set1_epi32((1 << TB) - 1),
                          klow = _mm512_set1_epi32(LOW), kf = _mm512_set1_epi32(4095);
            for (int x = 0; x < e; x++) {
                const uint32_t on = all & ~bm[x >> 2];
                for (int h = 0; h < nh; h++) {
                    const __mmask16 m = (__mmask16)(on >> 16 * h);
                    __m512i pr = _mm512_add_epi32(_mm512_load_si512(At[x] + 16 * h), _mm512_madd_epi16(w3[h], v3[h]));
                    pr = _mm512_add_epi32(
                        pr, _mm512_madd_epi16(w12[h], _mm512_or_si512(v1[h], _mm512_slli_epi32(v2[h], 16))));
                    const __m512i bs = _mm512_min_epi32(
                                      _mm512_max_epi32(_mm512_srai_epi32(_mm512_add_epi32(pr, kr), FB), kz), k255),
                                  f = _mm512_sub_epi32(pr, _mm512_slli_epi32(bs, FB));
                    const __mmask16 fl = _mm512_movepi32_mask(f);
                    const __m512i hp = _mm512_min_epi32(_mm512_srli_epi32(_mm512_abs_epi32(f), FB - 1 - LHP), kh);

                    const __m512i lv = _mm512_min_epi32(
                        _mm512_add_epi32(
                            _mm512_cvtepu8_epi32(_mm_load_si128((const __m128i *)(Ct[x] + 16 * h))),
                            _mm512_srl_epi32(_mm512_add_epi32(_mm512_add_epi32(e1[h], e1[h]), e2[h]), csh)),
                        _mm512_set1_epi32(127));
#if LEVEL == 4
                    const __m512i cl = _mm512_permutex2var_epi8(lut0, lv, lut1);
#else
                    const __m512i cl = load16(lut32, lv);
#endif
                    __m512i s = St[x & 1][h];
                    const __m512i en = _mm512_maskz_mov_epi32(
                        m, load16(T, _mm512_maskz_mov_epi32(
                                         m, _mm512_add_epi32(_mm512_slli_epi32(hp, TB),
                                                             _mm512_add_epi32(_mm512_slli_epi32(cl, TB + LHP),
                                                                              _mm512_and_si512(s, ktb))))));
                    __m512i s2 = _mm512_add_epi32(
                        _mm512_mullo_epi32(_mm512_and_si512(_mm512_srli_epi32(en, 9), kf), _mm512_srli_epi32(s, TB)),
                        _mm512_srli_epi32(en, 21));
                    const __mmask16 rn = _mm512_mask_cmplt_epu32_mask(m, s2, klow);
                    s2 = _mm512_mask_or_epi32(
                        s2, rn, _mm512_slli_epi32(s2, 16),
                        _mm512_maskz_expand_epi32(rn, _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)w))));
                    w += 2 * __builtin_popcount(rn);
                    if (w > wend) goto done;
                    St[x & 1][h] = _mm512_mask_mov_epi32(s, m, s2);
                    __m512i d = _mm512_srai_epi32(_mm512_slli_epi32(en, 24), 24);
                    d = _mm512_mask_sub_epi32(d, fl, kz, d);
                    __m512i v = _mm512_maskz_and_epi32(m, _mm512_add_epi32(bs, d), k255);
                    const __mmask16 es = _mm512_test_epi32_mask(en, _mm512_set1_epi32(256));
                    if (__builtin_expect(es, 0)) {
                        int32_t vv[16], bb[16];
                        _mm512_storeu_si512(vv, v);
                        _mm512_storeu_si512(bb, bs);
                        for (int i = 0; i < 16; i++)
                            if (es >> i & 1) {
                                if (esc == esc_end) goto done;
                                int dd = (int8_t)*esc;
                                dd = *esc++;
                                vv[i] = (bb[i] + ((fl >> i & 1) ? -dd : dd)) & 255;
                            }
                        v = _mm512_loadu_si512(vv);
                    }
                    const __m512i r = _mm512_min_epi32(
                        _mm512_srli_epi32(_mm512_abs_epi32(_mm512_sub_epi32(_mm512_slli_epi32(v, FB), pr)), 9), k255);
                    _mm_store_si128((__m128i *)(Vt[x] + 16 * h), _mm512_cvtepi32_epi8(v));
                    _mm_store_si128((__m128i *)(Rt[x] + 16 * h), _mm512_maskz_cvtepi32_epi8(m, r));
                    v3[h] = v2[h];
                    v2[h] = v1[h];
                    v1[h] = v;
                    e2[h] = e1[h];
                    e1[h] = _mm512_maskz_mov_epi32(m, r);
                }
            }
            for (int h = 0; h < nh; h++)
                for (int k = 0; k < 2; k++) _mm512_store_si512(S[k] + 16 * h, St[k][h]);
            for (int j0 = 0; j0 < nl; j0 += 16)
                for (int x0 = 0; x0 < e; x0 += 16)
                    for (int which = 0; which < 2; which++) {
                        __m128i c[16], d[16];
                        const uint8_t (*X)[32] = (const uint8_t (*)[32])(which ? Rt : Vt);
                        for (int i = 0; i < 16; i++) c[i] = _mm_load_si128((const __m128i *)(X[x0 + i] + j0));
                        for (int r = 0; r < 4; r++) {
                            for (int i = 0; i < 8; i++)
                                d[2 * i] = _mm_unpacklo_epi8(c[i], c[i + 8]),
                                      d[2 * i + 1] = _mm_unpackhi_epi8(c[i], c[i + 8]);
                            memcpy(c, d, sizeof c);
                        }
                        for (int i = 0; i < 16 && j0 + i < nl; i++) {
                            const int z = z0 + j0 + i, y = t - DL * z;
                            if (which) _mm_storeu_si128((__m128i *)(p.r + AT(&p, z, y, x0)), c[i]);
                            else
                                _mm256_storeu_si256((__m256i *)(p.v + AT(&p, z, y, x0)), _mm256_cvtepu8_epi16(c[i])),
                                    _mm_storeu_si128((__m128i *)(dst + ((size_t)z * e + y) * e + x0), c[i]);
                        }
                    }
        }
#elif LEVEL
        {
            for (int j0 = 0; j0 < nl; j0 += VW)
                for (int x0 = 0; x0 < e; x0 += VW) {
                    V a[VW];
                    for (int i = 0; i < VW; i++) a[i] = Vld32(A[j0 + i] + x0);
                    Vtranspose(a);
                    for (int i = 0; i < VW; i++) Vst32(At[x0 + i] + j0, a[i]);
                }
            for (int j0 = 0; j0 < nl; j0 += 16)
                for (int x0 = 0; x0 < e; x0 += 16) {
                    B16 c[16];
                    for (int i = 0; i < 16; i++) c[i] = Bld(C[j0 + i] + x0);
                    Btranspose(c);
                    for (int i = 0; i < 16; i++) Bst(Ct[x0 + i] + j0, c[i]);
                }
            enum { NV = 32 / VW };
            const int nh = (nl + VW - 1) / VW;
            V e1[NV], e2[NV], v1[NV], v2[NV], v3[NV], w0[NV], w1[NV], w2[NV], St[2][NV], on[NV];
            for (int h = 0; h < nh; h++) {
                int32_t u[4][VW];
                for (int i = 0; i < VW; i++)
                    u[0][i] = left[h * VW + i], u[1][i] = wr[0][h * VW + i], u[2][i] = wr[1][h * VW + i],
                    u[3][i] = wr[2][h * VW + i];
                v1[h] = v2[h] = v3[h] = Vld32(u[0]);
                w0[h] = Vld32(u[1]);
                w1[h] = Vld32(u[2]);
                w2[h] = Vld32(u[3]);
                e1[h] = e2[h] = Vset(0);
                St[0][h] = Vld32(S[0] + VW * h);
                St[1][h] = Vld32(S[1] + VW * h);
            }
            const V kr = Vset(2048), k255 = Vset(255), kz = Vset(0), kh = Vset(HP - 1), ktb = Vset((1 << TB) - 1),
                    klow = Vset(LOW), kf = Vset(4095), k127 = Vset(127), kesc = Vset(256);
            const Vcount csh = Vcnt(P.sh);
            for (int x = 0; x < e; x++) {
                if (!(x & 3)) {
                    const uint32_t o32 = all & ~bm[x >> 2];
                    for (int h = 0; h < nh; h++) on[h] = Vmask(o32 >> VW * h);
                }
                V *const Sx = St[x & 1];
                for (int h = 0; h < nh; h++) {
                    const V m = on[h];
                    const V pr = Vadd(Vld32(At[x] + VW * h), Vmac3(v1[h], w0[h], v2[h], w1[h], v3[h], w2[h]));
                    const V bs = Vmin(Vmax(Vsra(Vadd(pr, kr), FB), kz), k255), f = Vsub(pr, Vsll(bs, FB)),
                            fl = Vsra(f, 31), hp = Vmin(Vsrl(Vabs(f), FB - 1 - LHP), kh);
                    const V lv = Vmin(Vadd(Vld8(Ct[x] + VW * h), Vsrlv(Vadd(Vadd(e1[h], e1[h]), e2[h]), csh)), k127),
                            s = Sx[h];
                    const V en = Vand(m, Vlookup(T, lutT, lv, Vadd(Vsll(hp, TB), Vand(s, ktb))));
                    V st = Vadd(Vmul(Vand(Vsrl(en, 9), kf), Vsrl(s, TB)), Vsrl(en, 21));
                    const V rn = Vand(m, Vgt(klow, st));
                    const unsigned bits = Vbits(rn);
                    st = Vsel(rn, Vor(Vsll(st, 16), Vexpand(w, bits)), st);
                    w += 2 * __builtin_popcount(bits);
                    if (w > wend) goto done;
                    Sx[h] = Vsel(m, st, s);
                    const V d = Vsub(Vxor(Vsra(Vsll(en, 24), 24), fl), fl); /* negated where the fraction is negative */
                    V v = Vand(m, Vand(Vadd(bs, d), k255));
                    const unsigned es = Vbits(Vgt(Vand(en, kesc), kz));
                    if (__builtin_expect(es, 0)) {
                        int32_t vv[VW], bb[VW], ff[VW];
                        Vst32(vv, v);
                        Vst32(bb, bs);
                        Vst32(ff, fl);
                        for (int i = 0; i < VW; i++)
                            if (es >> i & 1) {
                                if (esc == esc_end) goto done;
                                const int dd = *esc++;
                                vv[i] = (bb[i] + (ff[i] ? -dd : dd)) & 255;
                            }
                        v = Vld32(vv);
                    }
                    const V r = Vand(m, Vmin(Vsrl(Vabs(Vsub(Vsll(v, FB), pr)), 9), k255));
                    Vst8(Vt[x] + VW * h, v);
                    Vst8(Rt[x] + VW * h, r);
                    v3[h] = v2[h];
                    v2[h] = v1[h];
                    v1[h] = v;
                    e2[h] = e1[h];
                    e1[h] = r;
                }
            }
            for (int h = 0; h < nh; h++)
                for (int k = 0; k < 2; k++) Vst32(S[k] + VW * h, St[k][h]);
            for (int j0 = 0; j0 < nl; j0 += 16)
                for (int x0 = 0; x0 < e; x0 += 16)
                    for (int which = 0; which < 2; which++) {
                        B16 c[16];
                        const uint8_t (*X)[32] = (const uint8_t (*)[32])(which ? Rt : Vt);
                        for (int i = 0; i < 16; i++) c[i] = Bld(X[x0 + i] + j0);
                        Btranspose(c);
                        for (int i = 0; i < 16 && j0 + i < nl; i++) {
                            const int z = z0 + j0 + i, y = t - DL * z;
                            if (which) Bst(p.r + AT(&p, z, y, x0), c[i]);
                            else Bst16(p.v + AT(&p, z, y, x0), c[i]), Bst(dst + ((size_t)z * e + y) * e + x0, c[i]);
                        }
                    }
        }
#else
        {
            int v1[32], v2[32], v3[32];
            for (int j = 0; j < nl; j++) v1[j] = v2[j] = v3[j] = left[j];
            for (int x = 0; x < e; x++)
                for (int j = 0; j < nl; j++) {
                    const int z = z0 + j, y = t - DL * z;
                    int v = 0, r = 0;
                    const int32_t pr = A[j][x] + wr[0][j] * v1[j] + wr[1][j] * v2[j] + wr[2][j] * v3[j];
                    if (!(bm[x >> 2] >> j & 1)) {
                        int bs, fl, h;
                        split(pr, &bs, &fl, &h);
                        uint32_t *s = &S[x & 1][j];
                        const uint8_t *rr = p.r + AT(&p, z, y, x);
                        int ql = C[j][x] + ((2 * rr[-1] + rr[-2]) >> P.sh);
                        ql = ql > 127 ? 127 : ql;
                        const uint32_t en = T[((size_t)(lut[ql] * HP + h) << TB) + (*s & ((1 << TB) - 1))];
                        *s = (en >> 9 & 4095) * (*s >> TB) + (en >> 21);
                        if (*s < LOW) {
                            if (w >= wend) goto done;
                            uint16_t u;
                            memcpy(&u, w, 2);
                            w += 2;
                            *s = *s << 16 | u;
                        }
                        int d = (int8_t)en;
                        if (en & 256) {
                            if (esc == esc_end) goto done;
                            d = *esc++;
                        }
                        v = (bs + (fl ? -d : d)) & 255;
                        r = mag(pr, v);
                    }
                    p.v[AT(&p, z, y, x)] = (uint16_t)v;
                    p.r[AT(&p, z, y, x)] = (uint8_t)r;
                    dst[((size_t)z * e + y) * e + x] = (uint8_t)v;
                    v3[j] = v2[j];
                    v2[j] = v1[j];
                    v1[j] = v;
                }
        }
#endif
        for (int j = 0; j < nl; j++) row_end(&p, z0 + j, t - DL * (z0 + j));
    }
    if (w != wend || esc != esc_end) goto done;
    for (int h = 0; h < 2; h++)
        for (int i = 0; i < ns; i++)
            if (S[h][i] != LOW) goto done;
    rc = 0;
done:
    free(zero);
    free(T);
    free(pay);
    free(m_);
    plane_free(&p);
    return rc;
}
#undef B16
#undef Bhi
#undef Bld
#undef Blo
#undef Bst
#undef Bst16
#undef Btranspose
#undef COL
#undef ISA
#undef LEVEL
#undef MADD
#undef V
#undef VW
#undef Vabs
#undef Vadd
#undef Vand
#undef Vbits
#undef Vcnt
#undef Vcount
#undef Vexpand
#undef Vgt
#undef Vld32
#undef Vld8
#undef Vlookup
#undef Vmac3
#undef Vmask
#undef Vmax
#undef Vmin
#undef Vmul
#undef Vor
#undef Vsel
#undef Vset
#undef Vsll
#undef Vsra
#undef Vsrl
#undef Vsrlv
#undef Vst32
#undef Vst8
#undef Vsub
#undef Vtranspose
#undef Vxor
#undef decode
#undef dot
#undef encode
#undef fit
#undef gram_block
#undef load16
#undef predict_all
#undef row_act
#undef row_pred
#undef solve
#undef vd8
#undef vf16
