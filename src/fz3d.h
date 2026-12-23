/* fz3d: lossless compression of uint8 CT chunks of 64^3 or 128^3 voxels.
 * Made for sharp, low-noise scans; see README.md for where it helps and where it does not. */
#ifndef FZ3D_H
#define FZ3D_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Output capacity that always suffices for fz3d_encode. 0 is never returned for edge 64 or 128. */
size_t fz3d_bound(int edge);
/* src: edge^3 bytes, z-major. Returns 0 on success. The output is never larger than edge^3 + 4 bytes. */
int fz3d_encode(const uint8_t *src, int edge, uint8_t *out, size_t cap, size_t *size);
/* Writes edge^3 bytes to dst. Returns 0 on success; damaged input is refused or decodes to wrong
 * values, but never reads or writes out of bounds. dst is undefined after a failure. */
int fz3d_decode(const uint8_t *in, size_t size, uint8_t *dst, int edge);
/* The instruction set in use: "avx512vnni", "avx512", "avx2", "neon" or "c". All give the same bytes. */
const char *fz3d_kernels(void);
/* For tests: use one of the sets above; NULL goes back to the automatic choice. Returns -1 if unavailable. */
int fz3d_use_kernels(const char *name);
#ifdef __cplusplus
}
#endif
#endif
