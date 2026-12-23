/* fz3d_check [128^3 raw files...]: exact rebuild, the same bytes from every instruction set, and damaged input.
 * Without files it uses made-up volumes. Run it under -fsanitize=address,undefined too. */
#include "fz3d.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif

static const char *const sets[] = {"c", "neon", "avx2", "avx512", "avx512vnni"};
static int bad;

static void made_up(int kind, int e, uint8_t *b) {
    for (int i = 0, z = 0; z < e; z++)
        for (int y = 0; y < e; y++)
            for (int x = 0; x < e; x++, i++) {
                const int wave = 90 + ((x * 3 + y * 2 + z) % 64) + (rand() & 3);
                b[i] = (uint8_t)(kind == 0   ? 0
                                 : kind == 1 ? rand() >> 4
                                 : kind == 2 ? wave
                                 : kind == 3 ? (x + y + z < e ? wave : 0)
                                 : kind == 4 ? ((x ^ y ^ z) & 8 ? 255 : 0)
                                             : (i == 7777 ? 200 : 0));
            }
}

static void check(const uint8_t *b, int e, const char *what) {
    const size_t n = (size_t)e * e * e, cap = fz3d_bound(e);
    uint8_t *first = NULL, *out = malloc(cap), *d = malloc(n);
    size_t size = 0;
    for (size_t k = 0; k < sizeof sets / sizeof *sets; k++) {
        if (fz3d_use_kernels(sets[k])) continue;
        size_t s = 0;
#ifdef __GLIBC__
        mallopt(M_PERTURB, 37 * (int)k + 90); /* fresh memory is never zero, and differs between the sets */
#endif
        if (fz3d_encode(b, e, out, cap, &s) || s > n + 4) bad++, printf("%s %s: encode\n", what, sets[k]);
        if (!first) {
            first = malloc(s); /* exact size, so that a sanitizer sees any read past the end */
            memcpy(first, out, size = s);
        } else if (s != size || memcmp(first, out, s)) bad++, printf("%s %s: other bytes\n", what, sets[k]);
        memset(d, 0xA5, n);
        if (fz3d_decode(first, size, d, e) || memcmp(b, d, n)) bad++, printf("%s %s: decode\n", what, sets[k]);
        for (int t = 0; t < (e == 64 ? 40 : 8); t++) {
            const size_t m = t % 5 ? size : (size_t)rand() % size;
            uint8_t *x = malloc(m + !m);
            memcpy(x, first, m);
            for (int i = 0; m && i < 1 + t % 4; i++) x[(size_t)rand() % (t & 1 || m < 300 ? m : 300)] ^= (uint8_t)(1 << (rand() & 7));
            fz3d_decode(x, m, d, e); /* may fail, or give wrong voxels; must not touch other memory */
            free(x);
        }
    }
    fz3d_use_kernels(NULL);
    printf("%s, edge %d: %.2f%%\n", what, e, 100.0 * size / n);
    free(first);
    free(out);
    free(d);
}

int main(int argc, char **argv) {
    static uint8_t raw[128 * 128 * 128], b[128 * 128 * 128];
    static const char *const names[] = {"zeros", "noise", "smooth", "masked", "steps", "one voxel"};
    srand(1);
    printf("automatic choice: %s\n", fz3d_kernels());
    for (int e = 64; e <= 128; e *= 2)
        for (int k = 0; k < 6; k++) made_up(k, e, b), check(b, e, names[k]);
    for (int a = 1; a < argc; a++) {
        FILE *f = fopen(argv[a], "rb");
        if (!f || fread(raw, 1, sizeof raw, f) != sizeof raw) return printf("cannot read %s\n", argv[a]), 2;
        fclose(f);
        check(raw, 128, argv[a]);
        for (int z = 0; z < 64; z++)
            for (int y = 0; y < 64; y++) memcpy(b + (z * 64 + y) * 64, raw + (z * 128 + y) * 128, 64);
        check(b, 64, argv[a]);
    }
    printf(bad ? "FAILED: %d\n" : "all good\n", bad);
    return bad != 0;
}
