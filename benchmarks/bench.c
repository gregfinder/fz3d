/* bench EDGE ROUNDS 128^3-raw-files...
 * Per file: name, then "bytes encode_ms decode_ms" for vc-delta3d fast, balanced, small, then fz3d with the automatic
 * instruction set, then fz3d held to AVX2. One thread, best of ROUNDS (twice as many for decoding). Every result is
 * decoded and compared. Links the vc-delta3d library. */
#include <fz3d.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vc_delta3d/codec.h>
enum { N = 5 };
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}
int main(int argc, char **argv) {
    const int e = atoi(argv[1]), rounds = atoi(argv[2]), k = 128 / e, presets[3] = {VC_FAST, VC_BALANCED, VC_SMALL};
    const size_t n = (size_t)e * e * e;
    static uint8_t s[128 * 128 * 128], b[128 * 128 * 128], d[128 * 128 * 128];
    uint8_t *own = malloc(fz3d_bound(e));
    for (int a = 3; a < argc; a++) {
        FILE *f = fopen(argv[a], "rb");
        if (!f || fread(s, 1, sizeof s, f) != sizeof s) return 2;
        fclose(f);
        size_t bytes[N] = {0};
        double enc[N] = {0}, dec[N] = {0};
        for (int c = 0; c < k * k * k; c++) {
            const int z = c / (k * k), y = c / k % k, x = c % k;
            for (int i = 0; i < e; i++)
                for (int j = 0; j < e; j++)
                    memcpy(b + ((size_t)i * e + j) * e, s + ((size_t)(z * e + i) * 128 + y * e + j) * 128 + x * e, e);
            for (int p = 0; p < N; p++) {
                if (p >= 3 && fz3d_use_kernels(p == 3 ? NULL : "avx2")) continue;
                double be = 1e9, bd = 1e9;
                size_t size = 0;
                uint8_t *out = NULL;
                for (int r = 0; r < rounds; r++) {
                    double t = now();
                    if (p < 3) {
                        vc_encode_options o = vc_default_options();
                        o.shape[0] = o.shape[1] = o.shape[2] = e;
                        o.preset = presets[p];
                        if (out) vc_free(out);
                        out = NULL;
                        if (!vc_compress(b, n, &o, &out, &size)) return 3;
                    } else if (fz3d_encode(b, e, own, fz3d_bound(e), &size)) return 3;
                    t = now() - t;
                    if (t < be) be = t;
                }
                for (int r = 0; r < 2 * rounds; r++) {
                    memset(d, 0xA5, n);
                    double t = now();
                    const int ok = p < 3 ? vc_decompress(out, size, d, n) : !fz3d_decode(own, size, d, e);
                    t = now() - t;
                    if (t < bd) bd = t;
                    if (!ok || memcmp(b, d, n)) return fprintf(stderr, "NOT EXACT: %s, coder %d\n", argv[a], p), 1;
                }
                if (out) vc_free(out);
                bytes[p] += size, enc[p] += be, dec[p] += bd;
            }
        }
        const char *slash = strrchr(argv[a], '/');
        printf("%s", slash ? slash + 1 : argv[a]);
        for (int p = 0; p < N; p++) printf(" %zu %.3f %.3f", bytes[p], enc[p], dec[p]);
        printf("\n");
        fflush(stdout);
    }
    return 0;
}
