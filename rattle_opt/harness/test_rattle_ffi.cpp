#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "fdps_rattle.h"
#include "particle_simulator.hpp"

namespace {

uint64_t ref_morton64(uint64_t x, uint64_t y, uint64_t z) {
    uint64_t out = 0;
    for (unsigned b = 0; b < 21; ++b) {
        out |= (((x >> b) & 1ULL) << (3 * b + 2));
        out |= (((y >> b) & 1ULL) << (3 * b + 1));
        out |= (((z >> b) & 1ULL) << (3 * b));
    }
    return out;
}

uint32_t ref_morton32(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t out = 0;
    for (unsigned b = 0; b < 10; ++b) {
        out |= (((x >> b) & 1U) << (3 * b + 2));
        out |= (((y >> b) & 1U) << (3 * b + 1));
        out |= (((z >> b) & 1U) << (3 * b));
    }
    return out;
}

}  // namespace

int main() {
    // 1. Direct FFI parity between proved Rattle base/opt kernels and independent bit-by-bit reference
    const size_t N = 4099;  // non-multiple of 4 and 8 to exercise SIMD tail loops
    std::vector<uint32_t> x32(N), y32(N), z32(N), b32(N), o32(N);
    std::vector<uint64_t> x64(N), y64(N), z64(N), b64(N), o64(N);

    uint64_t rng = 0xdeadbeefcafebabeULL;
    auto next_u64 = [&]() {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };

    for (size_t i = 0; i < N; ++i) {
        if (i < 16) {
            x32[i] = (i == 0) ? 0U : (i == 1 ? 0x3ffU : ((1U << (i % 10)) - 1U));
            y32[i] = (i == 0) ? 0U : (i == 1 ? 0x3ffU : (1U << ((i + 3) % 10)));
            z32[i] = (i == 0) ? 0U : (i == 1 ? 0x3ffU : (0x3ffU ^ (1U << (i % 10))));
            x64[i] = (i == 0) ? 0ULL : (i == 1 ? 0x1fffffULL : ((1ULL << (i % 21)) - 1ULL));
            y64[i] = (i == 0) ? 0ULL : (i == 1 ? 0x1fffffULL : (1ULL << ((i + 7) % 21)));
            z64[i] = (i == 0) ? 0ULL : (i == 1 ? 0x1fffffULL : (0x1fffffULL ^ (1ULL << (i % 21))));
        } else {
            x32[i] = static_cast<uint32_t>(next_u64() & 0x3ffU);
            y32[i] = static_cast<uint32_t>(next_u64() & 0x3ffU);
            z32[i] = static_cast<uint32_t>(next_u64() & 0x3ffU);
            x64[i] = next_u64() & 0x1fffffULL;
            y64[i] = next_u64() & 0x1fffffULL;
            z64[i] = next_u64() & 0x1fffffULL;
        }
    }

    fdps_rattle_morton3d_32_encode_base(x32.data(), N, y32.data(), N, z32.data(), N, b32.data(), N, N);
    fdps_rattle_morton3d_32_encode_opt(x32.data(), N, y32.data(), N, z32.data(), N, o32.data(), N, N);
    fdps_rattle_morton3d_64_encode_base(x64.data(), N, y64.data(), N, z64.data(), N, b64.data(), N, N);
    fdps_rattle_morton3d_64_encode_opt(x64.data(), N, y64.data(), N, z64.data(), N, o64.data(), N, N);

    for (size_t i = 0; i < N; ++i) {
        const uint32_t r32 = ref_morton32(x32[i], y32[i], z32[i]);
        if (b32[i] != r32 || o32[i] != r32) {
            std::fprintf(stderr, "30-bit FFI mismatch at %zu: ref=%u base=%u opt=%u\n", i, r32, b32[i], o32[i]);
            return 1;
        }
        const uint64_t r64 = ref_morton64(x64[i], y64[i], z64[i]);
        if (b64[i] != r64 || o64[i] != r64) {
            std::fprintf(stderr, "63-bit FFI mismatch at %zu: ref=%llu base=%llu opt=%llu\n",
                         i, (unsigned long long)r64, (unsigned long long)b64[i], (unsigned long long)o64[i]);
            return 1;
        }
    }

    // 2. Live FDPS MortonKey::getKey parity against proved Rattle FFI kernels
    PS::MortonKey<PS::TagMortonKeyNormal> mk;
    const double half_len = 2.0;
    const PS::F64vec center(0.25, -0.5, 0.125);
    mk.initialize(half_len, center);

#if defined(PARTICLE_SIMULATOR_USE_64BIT_KEY)
    constexpr int kLevMax = 21;
    constexpr int kLevMaxLo = 0;
#elif defined(PARTICLE_SIMULATOR_USE_96BIT_KEY)
    constexpr int kLevMax = 31;
    constexpr int kLevMaxLo = 10;
#else
    constexpr int kLevMax = 42;
    constexpr int kLevMaxLo = 21;
#endif
    const double nfactor = (1.0 / (half_len * 2.0)) * (1UL << kLevMax);
    const uint64_t nmax = (1UL << kLevMax) - 1;

    std::vector<PS::F64vec> pts(N);
    std::vector<uint64_t> hi_x(N), hi_y(N), hi_z(N), hi_rattle(N);
    std::vector<uint64_t> lo64_x(N), lo64_y(N), lo64_z(N), lo64_rattle(N);
    std::vector<uint32_t> lo32_x(N), lo32_y(N), lo32_z(N), lo32_rattle(N);

    for (size_t i = 0; i < N; ++i) {
        if (i == 0) {
            pts[i] = PS::F64vec(center.x - half_len - 1.0, center.y - half_len, center.z + half_len + 1.0);
        } else if (i == 1) {
            pts[i] = PS::F64vec(center.x + half_len, center.y - half_len, center.z);
        } else {
            double u0 = static_cast<double>(next_u64() >> 11) * (1.0 / (1ULL << 53));
            double u1 = static_cast<double>(next_u64() >> 11) * (1.0 / (1ULL << 53));
            double u2 = static_cast<double>(next_u64() >> 11) * (1.0 / (1ULL << 53));
            pts[i] = PS::F64vec(center.x + (u0 * 2.0 - 1.0) * half_len,
                                center.y + (u1 * 2.0 - 1.0) * half_len,
                                center.z + (u2 * 2.0 - 1.0) * half_len);
        }
        uint64_t nx = static_cast<uint64_t>((pts[i].x - center.x + half_len) * nfactor);
        uint64_t ny = static_cast<uint64_t>((pts[i].y - center.y + half_len) * nfactor);
        uint64_t nz = static_cast<uint64_t>((pts[i].z - center.z + half_len) * nfactor);
        nx = (((nx >> 63) & 0x1) == 1) ? 0 : nx;
        ny = (((ny >> 63) & 0x1) == 1) ? 0 : ny;
        nz = (((nz >> 63) & 0x1) == 1) ? 0 : nz;
        nx = (nx > nmax) ? nmax : nx;
        ny = (ny > nmax) ? nmax : ny;
        nz = (nz > nmax) ? nmax : nz;
        hi_x[i] = nx >> kLevMaxLo;
        hi_y[i] = ny >> kLevMaxLo;
        hi_z[i] = nz >> kLevMaxLo;
        lo64_x[i] = nx & 0x1fffffULL;
        lo64_y[i] = ny & 0x1fffffULL;
        lo64_z[i] = nz & 0x1fffffULL;
        lo32_x[i] = static_cast<uint32_t>(nx & 0x3ffU);
        lo32_y[i] = static_cast<uint32_t>(ny & 0x3ffU);
        lo32_z[i] = static_cast<uint32_t>(nz & 0x3ffU);
    }

    fdps_rattle_morton3d_64_encode_opt(hi_x.data(), N, hi_y.data(), N, hi_z.data(), N, hi_rattle.data(), N, N);
    fdps_rattle_morton3d_64_encode_opt(lo64_x.data(), N, lo64_y.data(), N, lo64_z.data(), N, lo64_rattle.data(), N, N);
    fdps_rattle_morton3d_32_encode_opt(lo32_x.data(), N, lo32_y.data(), N, lo32_z.data(), N, lo32_rattle.data(), N, N);

    for (size_t i = 0; i < N; ++i) {
        const PS::KeyT key = mk.getKey(pts[i]);
        if (key.hi_ != hi_rattle[i]) {
            std::fprintf(stderr, "FDPS getKey hi_ mismatch at %zu: got=%llu rattle=%llu\n",
                         i, (unsigned long long)key.hi_, (unsigned long long)hi_rattle[i]);
            return 2;
        }
#if defined(PARTICLE_SIMULATOR_USE_96BIT_KEY)
        if (key.lo_ != lo32_rattle[i]) {
            std::fprintf(stderr, "FDPS 96-bit getKey lo_ mismatch at %zu: got=%u rattle=%u\n",
                         i, key.lo_, lo32_rattle[i]);
            return 2;
        }
#elif !defined(PARTICLE_SIMULATOR_USE_64BIT_KEY)
        if (key.lo_ != lo64_rattle[i]) {
            std::fprintf(stderr, "FDPS 128-bit getKey lo_ mismatch at %zu: got=%llu rattle=%llu\n",
                         i, (unsigned long long)key.lo_, (unsigned long long)lo64_rattle[i]);
            return 2;
        }
#endif
    }

    // 3. Also verify TagMortonKeyMeshBased2::getKey (96/128-bit mode, 64-bit prints debug stdout upstream)
#if !defined(PARTICLE_SIMULATOR_USE_64BIT_KEY)
    PS::MortonKey<PS::TagMortonKeyMeshBased2> mk2;
    mk2.initialize(PS::F64vec(2.0, 2.0, 2.0), PS::F64vec(0.0, 0.0, 0.0),
                   PS::F64vec(-2.0, -2.0, -2.0), PS::S32vec(0, 0, 0), 3, PS::F64vec(0.5, 0.5, 0.5));
    for (size_t i = 2; i < 64; ++i) {
        PS::KeyT k = mk2.getKey(pts[i]);
        PS::S32vec cid = mk2.getPMCellID(k);
        if (cid.x < -1 || cid.x > 8 || cid.y < -1 || cid.y > 8 || cid.z < -1 || cid.z > 8) {
            std::fprintf(stderr, "FDPS MeshBased2 round-trip out of range at %zu\n", i);
            return 3;
        }
    }
#endif

    std::printf("PASS: FDPS MortonKey parity verified across %zu points (0 LSB diff vs Rattle & bit-exact ref).\n", N);
    return 0;
}
