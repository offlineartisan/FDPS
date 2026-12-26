# Target Sheet: FDPS (`FDPS/FDPS`)

## 1. Repository & Upstream Policy

- **Upstream URL:** `https://github.com/FDPS/FDPS`
- **Base branch:** `master` (checked at `f00db6482ad0d2dc197cff18d09fe50e60cce8c8`)
- **Root license:** MIT (`LICENSE`, Copyright (c) 2015- FDPS development team)
- **Target file license:** `src/morton_key3.hpp` — MIT (no separate copyleft header; `copyleft_flag: false`)
- **AI policy:** None stated (`CONTRIBUTING.md` absent; `README.md` has no AI restriction)
- **Issue-first policy:** None stated
- **Formatter / style:** Header-only C++17 (`#pragma once`, 4-space indent, `ParticleSimulator` namespace, `U64`/`U32`/`F64`/`F64vec` typedefs). No `.clang-format` in repo.
- **Work in flight (open PRs checked 2026-12-26):**
  - `#20` (`src/tree.hpp`), `#17` (`ps_defs.hpp`, `tree_for_force_impl.hpp`, `tree_for_force_impl_force.hpp`), `#12` (`particle_system.hpp`), `#11` (`particle_system.hpp`, `tree_for_force.hpp`, `tree_for_force_impl.hpp`).
  - **Zero open PR conflicts** with `src/morton_key3.hpp`.

## 2. Intended Execution Environments & Build Matrix

| Target / Preset | Hot-Path Backend | Compiler / Arch | Default FP Contraction | Stack Constraints | Verification Method |
|---|---|---|---|---|---|
| Default Linux x86-64 (`sample/c++/nbody`) | Scalar 128-bit Morton key (`src/morton_key3.hpp`) | `g++ -std=c++17 -O3` (baseline x86-64) | `-ffp-contract=fast` (integer Morton path unaffected) | Standard desktop/HPC stack | Native (pinned CPU-0) |
| HPC x86-64 BMI2 (`-mbmi2` / `-march=native`) | BMI2 `PDEP` 3D Morton (`#ifdef __BMI2__`) | `g++ -std=c++17 -O3 -mbmi2` | N/A (exact integer path) | Standard HPC stack | Native (pinned CPU-0) |
| 64-bit / 96-bit key modes | `PARTICLE_SIMULATOR_USE_64BIT_KEY` / `96BIT_KEY` | `g++ -std=c++17 -O3` | N/A (exact integer path) | Standard | Native (pinned CPU-0) |
| ARM64 Linux (`aarch64-linux-musl`) | Portable 7-bit LUT fallback | `zig cc -target aarch64-linux-musl -O3` | N/A (exact integer path) | Standard | Emulated (`qemu-aarch64-static`, correctness only) |
| CUDA host/device (`nvcc`) | Portable 7-bit LUT (`!defined(__CUDA_ARCH__)` guards BMI2) | `nvcc -std=c++17` | N/A | Device/host safe | Not tested (no CUDA run) |

## 3. Configuration Options

| Option | Default | Effect on output | Effect on speed/memory | Upstream builds |
|---|---|---|---|---|
| Default (128-bit key) | Default (`hi_` + `lo_`, 21+21 = 42 levels) | 128-bit `KeyT` | Calls 63-bit Morton interleave twice per particle | `sample/c++/nbody/Makefile` |
| `-DPARTICLE_SIMULATOR_USE_64BIT_KEY` | Off | 64-bit `KeyT` (21 levels) | Calls 63-bit Morton interleave once per particle | Commented option in `nbody/Makefile` |
| `-DPARTICLE_SIMULATOR_USE_96BIT_KEY` | Off | 96-bit `KeyT` (21+10 = 31 levels) | Calls 63-bit + 30-bit Morton interleave per particle | Supported in `morton_key3.hpp` & `key_type.hpp` |
| `-mbmi2` / `-march=native` | Off in `nbody/Makefile` | Bit-identical (`0 LSB`) | Enables hardware `_pdep_u64`/`_pdep_u32` | User HPC flags |

## 4. Shipped-Build Impact Truth Table

- `src/morton_key3.hpp`: executed on **every particle** during `TreeForForce::mortonSortLocalTreeOnly` (`tp_glb_[i].setFromEP(epj_org_[i], i, morton_key_)` -> `MortonKey<TagMortonKeyNormal>::getKey` and `MortonKey<TagMortonKeyMeshBased2>::getKey`), in every 3D FDPS simulation (N-body, SPH, DEM, PM3, TreePM).
- No alternate external library bypasses `MortonKey::getKey`.

## 5. Numerical & Cross-Backend Contract

- **Regime A (Exact integer bit-interleaving, `0 LSB` drift):**
  - 63-bit 3D Morton: for `x, y, z in [0, 2^21 - 1]`, bit `3*b + 2` is bit `b` of `x`, bit `3*b + 1` is bit `b` of `y`, bit `3*b` is bit `b` of `z` (`b in 0..20`).
  - 30-bit 3D Morton: for `x, y, z in [0, 2^10 - 1]`, bit `3*b + 2` is bit `b` of `x`, bit `3*b + 1` is bit `b` of `y`, bit `3*b` is bit `b` of `z` (`b in 0..9`).
  - Floating-point coordinate scaling `(pos - cen + hlen) * nfactor` and clamping in `getKey` are left **untouched**, so `getKey` is bit-identical across all 3 key modes and both `TagMortonKeyNormal` and `TagMortonKeyMeshBased2`.
- **Two references:**
  1. Unmodified upstream `MortonKey::separateBit` / `separateBit32` / `getKey` (compatibility oracle).
  2. Independent bit-by-bit loop specification `sum_{b} (((x>>b)&1)<<(3b+2) | ((y>>b)&1)<<(3b+1) | ((z>>b)&1)<<(3b))` AND proved Rattle FFI kernels `fdps_rattle_morton3d_64_encode_{base,opt}` / `fdps_rattle_morton3d_32_encode_{base,opt}`.

## 6. Stack Frame Budget

- Baseline `MortonKey::getKey` stack frame: minimal register-only leaf (`<= 64 B`).
- Candidate LUT tables are `static constexpr` in `.rodata` (`1,536 bytes` total = `3 * 128 * 4 B`), adding **0 bytes** of stack frame.

## 7. Role of Rattle on Each Target

- **x86-64 Linux:** Proved Rattle kernels (`fdps_base`, `fdps_opt`, reusing `@rattle_dsp_proofs//dsp_core`, 0 axioms) + direct C++ FFI oracle and AVX2 batch ceiling (`libfdps_rattle.so`).
- **All shipped targets (x86-64 default, x86-64 BMI2, ARM64, CUDA):** Clean native header-only C++ patch in `src/morton_key3.hpp` with zero Rattle dependencies.
