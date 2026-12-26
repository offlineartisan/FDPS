#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "fdps_rattle.h"
#include "particle_simulator.hpp"

int main() {
    constexpr size_t N = 262144;
    constexpr int ROUNDS = 25;

    std::vector<PS::F64vec> pts(N);
    std::vector<uint64_t> x64(N), y64(N), z64(N), o64(N);
    std::vector<uint32_t> x32(N), y32(N), z32(N), o32(N);
    std::vector<PS::KeyT> keys(N);

    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_u64 = [&]() {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };
    for (size_t i = 0; i < N; ++i) {
        pts[i].x = static_cast<double>(next_u64() >> 11) * (1.0 / (1ULL << 53)) * 2.0 - 1.0;
        pts[i].y = static_cast<double>(next_u64() >> 11) * (1.0 / (1ULL << 53)) * 2.0 - 1.0;
        pts[i].z = static_cast<double>(next_u64() >> 11) * (1.0 / (1ULL << 53)) * 2.0 - 1.0;
        x64[i] = next_u64() & 0x1fffffULL;
        y64[i] = next_u64() & 0x1fffffULL;
        z64[i] = next_u64() & 0x1fffffULL;
        x32[i] = static_cast<uint32_t>(x64[i] & 0x3ffU);
        y32[i] = static_cast<uint32_t>(y64[i] & 0x3ffU);
        z32[i] = static_cast<uint32_t>(z64[i] & 0x3ffU);
    }

    PS::MortonKey<PS::TagMortonKeyNormal> mk;
    mk.initialize(1.0, PS::F64vec(0.0, 0.0, 0.0));

    auto bench = [&](const char* label, auto fn) {
        // Warm-up
        for (int w = 0; w < 3; ++w) fn();
        std::vector<double> us;
        us.reserve(ROUNDS);
        for (int r = 0; r < ROUNDS; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            fn();
            auto t1 = std::chrono::steady_clock::now();
            us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(us.begin(), us.end());
        double med = us[us.size() / 2];
        std::printf("%-26s median = %8.2f us  (%5.2f ns/ptcl)\n", label, med, med * 1000.0 / N);
    };

    volatile uint64_t sink = 0;
    bench("fdps_getKey_batch", [&]() {
        for (size_t i = 0; i < N; ++i) keys[i] = mk.getKey(pts[i]);
        sink ^= keys[N - 1].hi_;
    });
    bench("rattle_base_morton64", [&]() {
        fdps_rattle_morton3d_64_encode_base(x64.data(), N, y64.data(), N, z64.data(), N, o64.data(), N, N);
        sink ^= o64[N - 1];
    });
    bench("rattle_opt_morton64_avx2", [&]() {
        fdps_rattle_morton3d_64_encode_opt(x64.data(), N, y64.data(), N, z64.data(), N, o64.data(), N, N);
        sink ^= o64[N - 1];
    });
    bench("rattle_base_morton32", [&]() {
        fdps_rattle_morton3d_32_encode_base(x32.data(), N, y32.data(), N, z32.data(), N, o32.data(), N, N);
        sink ^= o32[N - 1];
    });
    bench("rattle_opt_morton32_avx2", [&]() {
        fdps_rattle_morton3d_32_encode_opt(x32.data(), N, y32.data(), N, z32.data(), N, o32.data(), N, N);
        sink ^= o32[N - 1];
    });

    return (sink == 123456789ULL) ? 1 : 0;
}
