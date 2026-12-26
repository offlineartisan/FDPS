#ifndef FDPS_RATTLE_H
#define FDPS_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Preconditions: x_len >= n, y_len >= n, z_len >= n, out_len >= n;
 * non-NULL pointers; out does not alias x, y, z.
 * Encodes 10-bit coordinates (x<<2 | y<<1 | z) into 30-bit 3D Morton keys. */
void fdps_rattle_morton3d_32_encode_base(
    const uint32_t *x_ptr, size_t x_len,
    const uint32_t *y_ptr, size_t y_len,
    const uint32_t *z_ptr, size_t z_len,
    uint32_t *out_ptr, size_t out_len,
    size_t n);

void fdps_rattle_morton3d_32_encode_opt(
    const uint32_t *x_ptr, size_t x_len,
    const uint32_t *y_ptr, size_t y_len,
    const uint32_t *z_ptr, size_t z_len,
    uint32_t *out_ptr, size_t out_len,
    size_t n);

/* Preconditions: x_len >= n, y_len >= n, z_len >= n, out_len >= n;
 * non-NULL pointers; out does not alias x, y, z.
 * Encodes 21-bit coordinates (x<<2 | y<<1 | z) into 63-bit 3D Morton keys. */
void fdps_rattle_morton3d_64_encode_base(
    const uint64_t *x_ptr, size_t x_len,
    const uint64_t *y_ptr, size_t y_len,
    const uint64_t *z_ptr, size_t z_len,
    uint64_t *out_ptr, size_t out_len,
    size_t n);

void fdps_rattle_morton3d_64_encode_opt(
    const uint64_t *x_ptr, size_t x_len,
    const uint64_t *y_ptr, size_t y_len,
    const uint64_t *z_ptr, size_t z_len,
    uint64_t *out_ptr, size_t out_len,
    size_t n);

#ifdef __cplusplus
}
#endif

#endif /* FDPS_RATTLE_H */
