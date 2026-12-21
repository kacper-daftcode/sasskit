# Changelog

All notable changes to `sasskit` are documented in this file.

## [2.0.0] — Unreleased (`2.0.0-dev`)

Complete v2 rebuild of `sasskit` as a zero-dependency pure-Python 3.11+ post-compilation Blackwell SASS auditor, deterministic rewriter, TDP/DVFS physics engine, 4-gate certified tuner, and `.nvlop` tasklet factory targeting SM120, SM103a, SM100a, SM121a, and Day-1 SM107.

### Added
- **38-Rule RD1–RD9 Static Silicon-Law Auditor (`sasskit.audit`):**
  - `COM-001..018`: 6-entry zero-write-snoop `.reuse` RFC verifier, `MOV` pipe-flip latency floors, OPEX (`Y=1` with `S>=12`), `[Wx:Y:S01] -> [Bx]` barrier arming, `DEPBAR.LE S>=4`, `R2UR -> Stage-0`, `LDGSTS.BYPASS` WAW, async proxy fences (`FENCE.VIEW.ASYNC.S`), `IMAD.WIDE` bank parity & quad-UR alignment, non-FTZ `ex2.approx` wrappers, and PDL pre-exit redundant fences.
  - `S120-001..007`: SM120 Port-B overload, missing `.ENL2`, streaming `L2::evict_first`, `HMMA` yield polarization, `SHFL || FFMA` lock-in, `STG.CS` GDDR7 spill, and I$ pressure.
  - `S103-001..013`: B300 `FFMA2 x {IMAD, HFMA2}` anti-pairing, 6-read RF wall, `MUFU.EX2` pacing, `LDTM`/`STTM` `16x256b` cliffs, `CREDUX`, `STS.128` throttle, 32 KiB I$, `L2::64B`, hoisted barriers above `STTM`, and `tcgen05` `UR/UP` 5-tier latency & `[Y=1, S12..S15]` collapse.
- **14 Deterministic SASS-to-SASS Rewrite Passes (`sasskit.rewrite`):**
  - Core/architecture passes: `reuse-inject`, `ws-yield-polarize`, `sm120-shfl-ffma-y0`, `l2-policy` (including `selective-stream0/1` and `fix-enl2`), `sm120-port-balance`, `b300-ffma2-ur`, `b300-credux`, `reg-rescue`, and `coexec-polite`.
  - Peephole & Track I passes: `fhfma-peephole`, `udp-offload`, `ldcu-offload`, `bank-parity`, and `pred-to-bra`, with prologue/site NOP scavenging and Gate 0 + Gate 1 atomic rollback.
- **Pure-Stdlib Physics Engine (`sasskit.physics`):**
  - Consolidated 5-family feature extraction, calibrated SM120 (400 W) and B300 (1,100 W) hybrid TDP/DVFS predictors (`rules/models/`), `GovernorStateModelV2`, exact pure-Python Student's `t` + Holm-Bonferroni metrology, and Track G multi-kernel dispatch/PDL/CUDA Graph latency modeling (`sasskit graph`).
- **4-Gate Certified Tuner & Production `.so` Certification (`sasskit.certify`, `sasskit.tune`):**
  - Stage 1 `SchedConfig` + RA portfolio + Stage 1b Track I passes + Round 2 compositional synthesis + Stage 2 5-bucket physical diversity M4.7 window search + Family-Diversified round-robin Gate 3 queueing.
  - `DualProcessSoBenchExecutor` + `run_so_bench_daemon_loop` to eliminate `libcudart` static-fatbin `dlopen` collisions when benchmarking patched CUDA C++ `.so` extensions.
  - `compose_multi_kernel_cubin` for splicing multiple certified kernel symbols into one verified cubin, plus page-aligned `ET_DYN` `.so` patching with in-place zlib fatbin fallback.
- **Zero-Dependency C11 `LD_PRELOAD` Hook & Registry (`csrc/libsasskit_hook.c`, `sasskit.store`):**
  - Standalone C11 `libsasskit_hook.so` (`-std=c11 -O2 -Wall -Wextra -Werror`, built-in FIPS-180-4 SHA-256) with `record`/`apply` modes and `dlsym`/`cudaGetDriverEntryPoint*` interposition.
- **Symbolic Forge, `.nvlop` Factory & Fleet Tooling (`sasskit.forge`, `sasskit.nvlop`, `sasskit.deploy`):**
  - `forge extract` / `forge compile` (`SymbolicRegs` + `cubit ra --mode full`), `build-nvlop` (V1–V6 repair + Ed25519 signing), `fleet-watch`, and `harvest-laws` Day-1 onboarding (`rules/schema_harvest.toml`).
- **Packaging, Portability & CI:**
  - Added `physics-train` optional extra in `pyproject.toml`, English `docs/ARCHITECTURE.md`, portable external-host test/script path resolution, and GitHub Actions CI (`python` 3.11/3.12 pure-stdlib matrix + `hook-c11` build check).

### Changed
- Fixed stale `31-rule` CLI help text to `38-rule` and updated CLI description to reflect `sasskit.physics` and all 10 subcommands.
- Replaced legacy hand-rolled v0.1 ELF/decoder/recolor internals with frozen SASS IR backed by optional `cubit` PyO3 v2.

---

## [0.1-legacy] — 2026-06-25

Archived at git tag `v0.1-legacy`.

- Initial public prototype featuring a standalone Python ELF/cubin parser (`core/cubin.py`), regex SASS decoder, basic CFG/liveness/interference analysis, DSatur register recoloring with binary trampoline patching (`recolor/`), randomized stall mutation (`schedule/reforge.py`), and an early LLM hot-loop forge prototype (`forge/`).
