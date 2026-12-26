> **AI disclosure:** AI agents wrote this patch, its tests and this description, working under my direction.

This patch speeds up 3D Morton key generation in `MortonKey::getKey` (`src/morton_key3.hpp`) for every 3D FDPS simulation during local and global tree construction. On pinned CPU-0 (AMD Ryzen 9 7900X3D, GCC 16.2.1 `-std=c++17 -O3`, 262,144 particles), default 128-bit `getKey` drops from 7.42 ns to 5.30 ns per particle (1.40x faster), and with `-mbmi2` it drops from 7.64 ns to 2.87 ns per particle (2.66x faster).

## What users get

Measured on an AMD Ryzen 9 7900X3D (x86-64 Linux, pinned to CPU 0 via `taskset -c 0`, median of 25 rounds after 3 warm-up rounds, 262,144 particles in `[-1, 1]^3`, `g++ 16.2.1 -std=c++17 -O3`):

| Key mode & flags | Before (`master`) | After | Speedup |
|---|---:|---:|---:|
| Default 128-bit (`-O3`, no `-mbmi2`) | 1945.37 us (7.42 ns/ptcl) | 1389.33 us (5.30 ns/ptcl) | 1.40x |
| Default 128-bit (`-O3 -mbmi2`) | 2002.90 us (7.64 ns/ptcl) | 751.72 us (2.87 ns/ptcl) | 2.66x |
| 64-bit (`-DPARTICLE_SIMULATOR_USE_64BIT_KEY -O3`) | 1958.19 us (7.47 ns/ptcl) | 850.76 us (3.25 ns/ptcl) | 2.30x |
| 64-bit (`-DPARTICLE_SIMULATOR_USE_64BIT_KEY -O3 -mbmi2`) | 1764.51 us (6.73 ns/ptcl) | 660.11 us (2.52 ns/ptcl) | 2.67x |
| 96-bit (`-DPARTICLE_SIMULATOR_USE_96BIT_KEY -O3`) | 2527.25 us (9.64 ns/ptcl) | 2531.47 us (9.66 ns/ptcl) | 1.00x |
| 96-bit (`-DPARTICLE_SIMULATOR_USE_96BIT_KEY -O3 -mbmi2`) | 1961.53 us (7.48 ns/ptcl) | 802.20 us (3.06 ns/ptcl) | 2.45x |

Who sees no change: 2D simulations (`src/morton_key2.hpp` is untouched) and 96-bit key builds compiled without `-mbmi2` (flat at 1.00x).

Cost on a minimal linked `MortonKey::getKey` binary (`g++ -std=c++17 -O3`):
- Linked `text`+`.rodata` size: 2,637 B -> 3,957 B (+1,320 B on default `-O3` from three 128-entry `U32` tables totaling 1.5 KiB); 2,637 B -> 2,193 B (-444 B) with `-mbmi2` (tables are omitted under `__BMI2__`).
- Stack usage (`-fstack-usage` on `getKey`): 16 B -> 24 B (+8 B) on default `-O3`; 16 B -> 8 B (-8 B) with `-mbmi2`.
- Runtime helpers (`nm -u`): 0 new symbols.
- Code added: +98 / -8 lines in `src/morton_key3.hpp`.

## What changed

- `src/morton_key3.hpp`: added `ParticleSimulator::detail::interleaveMorton3D64` (21-bit axes to 63-bit key) and `interleaveMorton3D32` (10-bit axes to 30-bit key). On x86-64 builds with `__BMI2__` (and not `__CUDA_ARCH__`), both use `_pdep_u64` / `_pdep_u32`. On all other targets, they look up 7-bit chunks in three 128-entry `U32` tables (`kMorton3D7BitX/Y/Z`, 1.5 KiB total) to avoid repeated 64-bit shift-and-mask chains and 64-bit immediate loads.
- Updated `MortonKey<TagMortonKeyNormal>::getKey` and `MortonKey<TagMortonKeyMeshBased2>::getKey` (reached by `TreeParticle::setFromFP/EP/SP` during `TreeForForce::mortonSortLocalTreeOnly`) to call these helpers. Coordinate normalization and clamping are unchanged.

## Testing

> **Parity scope:** "bit-exact", "0 ULP", "0 LSB" and similar wording here means our tests found no differences on x86-64 Linux (GCC 16.2.1) and emulated aarch64-linux-musl (Zig C++ / QEMU), with the compilers and flags we used. We have not tested other architectures.

- Bit-exact parity against unmodified `master`, an independent bit-by-bit reference loop, and our separate Rattle FFI kernels across 4,099 points (including clamping boundaries) in all 3 key modes (`default 128-bit`, `96-bit`, `64-bit`) under `-O3`, `-O3 -mbmi2`, and `-O3 -fsanitize=address,undefined` (9/9 runs passed, 0 LSB differences).
- End-to-end `sample/c++/nbody` (`g++ -std=c++17 -O3 -Wall`, `-n 256 -t 0.1 -d 0.1`): output files byte-identical to `master`.
- Table regeneration check confirmed every entry of `kMorton3D7BitX/Y/Z` matches `sum_{b=0..6} (((v >> b) & 1) << (3 * b)) << shift`.
- Target coverage: x86-64 Linux GCC 16.2.1 (run), aarch64-linux-musl via `zig c++` + `qemu-aarch64-static` including `morton_key3.hpp` directly (run, 2,048 points, 0 LSB differences), CUDA/nvcc and macOS/Windows (not tested).

## Proof

> **Proof scope:** the proofs cover our separate Rattle kernels, not this patch.

Our separate local `rattle-opt` branch (not published) proves 30-bit (`morton3d_32_encode_base` / `morton3d_32_encode_opt`) and 63-bit (`morton3d_64_encode_base` / `morton3d_64_encode_opt`) 3D Morton batch encoders reusing `@rattle_dsp_proofs//dsp_core` with 0 axioms (`bazel test @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...` passed).
