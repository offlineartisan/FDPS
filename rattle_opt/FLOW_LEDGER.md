# Flow Ledger: FDPS (`FDPS/FDPS`)

## 1. Gate & Policy Verdict

- **Upstream:** `FDPS/FDPS` (`master` @ `f00db6482ad0d2dc197cff18d09fe50e60cce8c8`)
- **License:** MIT (`LICENSE` and `src/morton_key3.hpp`, permissive; `copyleft_flag: false`)
- **AI policy:** None stated (`CONTRIBUTING.md` absent; `README.md` has no AI restriction)
- **Issue-first policy:** None stated
- **Open PR conflicts:** None touching `src/morton_key3.hpp` (open PRs `#11`, `#12`, `#17`, `#20` touch `particle_system.hpp`, `ps_defs.hpp`, `tree.hpp`, `tree_for_force*.hpp`)
- **Jev proof-catalog fit (from `batch2/roster.json`):** `coverage = 1.88` (`2. Composed`), `closest_family = morton_spatial` (`p = 1.0`), `native_opt_headroom = 1.4`
- **Local branches:**
  - `rattle-opt`: standalone Rattle proofs, C ABI bridge, FFI harness, target sheet, ledger, PR draft
  - `opt/morton3d-lut-bmi2` (`b76793b3e9993b9f7ecbc83d0576bf56f3ddccd3`): clean native C++ patch touching only `src/morton_key3.hpp`

## 2. Proved Rattle Crates (x86-64 Linux, 0 Axioms)

- `@rattle_dsp_proofs//dsp_core:dsp_core_test` — PASSED (0 axioms)
- `//base:fdps_base_test` (`morton3d_32_encode_base`, `morton3d_64_encode_base`, `#![total]`) — PASSED (0 axioms)
- `//opt:fdps_opt_test` (`morton3d_32_encode_opt` AVX2 `u32x8`, `morton3d_64_encode_opt` AVX2 `u64x4`, `#![total]`) — PASSED (0 axioms)
- `//:fdps_bridge` and `//:libfdps_rattle.so` — BUILT; `0` `ud2` traps across all 4 exported `fdps_rattle_*` symbols; `dup_scan.py --min 2` reports 0 duplicates of `dsp_core`.
- **Planted-bug check (Rattle):** changing `ex << 2` to `ex << 1` in `morton64_u64x4` caused `bazel test //opt:fdps_opt_test` to fail; restored and re-passed.

## 3. Native Backport (`opt/morton3d-lut-bmi2`) & Verification

- **Bucket A (shipped in `src/morton_key3.hpp`):**
  - `detail::interleaveMorton3D64` (21-bit -> 63-bit) and `detail::interleaveMorton3D32` (10-bit -> 30-bit) used by `MortonKey<TagMortonKeyNormal>::getKey` and `MortonKey<TagMortonKeyMeshBased2>::getKey` across 128-bit (default), 96-bit, and 64-bit key modes.
  - Under `#if defined(__BMI2__) && !defined(__CUDA_ARCH__)`: hardware `_pdep_u64` / `_pdep_u32`.
  - Default portable fallback: 3 × 128-entry `U32` 7-bit lookup tables (`1,536 B` in `.rodata`, verified by `scripts/gen_morton_lut.py --verify`).
- **Bucket B (Rattle-only):** AVX2 `u64x4` / `u32x8` batch encoders in `rattle_opt/opt/` (FDPS's `MortonKey::getKey(F64vec)` is a per-particle scalar API).
- **Parity & tests:**
  - Direct C++ FFI parity vs `libfdps_rattle.so` and independent bit-by-bit reference across 4,099 points (including clamping boundaries and SIMD tails): **0 LSB differences** across 9/9 builds (128-bit, 96-bit, 64-bit × default `-O3`, `-O3 -mbmi2`, `-O3 -fsanitize=address,undefined`).
  - Native planted-bug checks: corrupting `kMorton3D7BitZ[1]` (`0x1 -> 0x2`) and corrupting BMI2 mask (`0x4924924924924924ULL -> 0x4924924924924920ULL`) were both caught by `test_rattle_ffi`.
  - Emulated ARM64 (`zig c++ -target aarch64-linux-musl -std=c++17 -O3` + `qemu-aarch64-static`, including `morton_key3.hpp` directly): PASS across 2,048 points (0 LSB diff).
  - End-to-end shipped `sample/c++/nbody` (`g++ -std=c++17 -O3 -Wall`, `-n 256 -t 0.1 -d 0.1`): output files byte-identical (`diff -rq` exit 0).

## 4. Pinned CPU-0 Benchmarks & Cost

- **Machine:** x86-64 Linux, AMD Ryzen 9 7900X3D, pinned `taskset -c 0`, 25 rounds (3 warm-up), N = 262,144 particles, `g++ 16.2.1 -std=c++17 -O3`.

| Configuration | `upstream-shipped` | `native-backport` | Speedup |
|---|---:|---:|---:|
| Default 128-bit (`-O3`, no `-mbmi2`) | 1945.37 us (7.42 ns/ptcl) | 1389.33 us (5.30 ns/ptcl) | **1.40x** |
| Default 128-bit (`-O3 -mbmi2`) | 2002.90 us (7.64 ns/ptcl) | 751.72 us (2.87 ns/ptcl) | **2.66x** |
| 64-bit key (`-O3`, no `-mbmi2`) | 1958.19 us (7.47 ns/ptcl) | 850.76 us (3.25 ns/ptcl) | **2.30x** |
| 64-bit key (`-O3 -mbmi2`) | 1764.51 us (6.73 ns/ptcl) | 660.11 us (2.52 ns/ptcl) | **2.67x** |
| 96-bit key (`-O3`, no `-mbmi2`) | 2527.25 us (9.64 ns/ptcl) | 2531.47 us (9.66 ns/ptcl) | 1.00x (flat) |
| 96-bit key (`-O3 -mbmi2`) | 1961.53 us (7.48 ns/ptcl) | 802.20 us (3.06 ns/ptcl) | **2.45x** |

- **Proved Rattle FFI batch reference (pure integer 21-bit/10-bit encode, N = 262,144):**
  - `rattle_base_morton64`: 302.62 us (1.15 ns/ptcl)
  - `rattle_opt_morton64_avx2`: 260.97 us (1.00 ns/ptcl)
  - `rattle_base_morton32`: 113.92 us (0.43 ns/ptcl)
  - `rattle_opt_morton32_avx2`: 112.58 us (0.43 ns/ptcl)
- **Complete cost (`cost_probe.cpp`, `g++ -std=c++17 -O3`):**
  - Linked `text` (`size`): 2,637 B -> 3,957 B (`+1,320 B` default `-O3` due to 1.5 KiB `.rodata` LUT); 2,637 B -> 2,193 B (`-444 B`) with `-mbmi2`.
  - Stack frame (`call_getKey`, `-fstack-usage`): 16 B -> 24 B (`+8 B` default `-O3`), 16 B -> 8 B (`-8 B`) with `-mbmi2`.
  - Runtime helpers (`nm -u`): 0 new undefined symbols.
  - Maintenance: +98 / -8 lines in `src/morton_key3.hpp`.
