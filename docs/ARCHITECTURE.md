# `sasskit` v2 Architecture

`sasskit` v2 is a post-compilation NVIDIA Blackwell SASS auditor, deterministic rewriter, TDP/DVFS physics engine, 4-gate certified tuner, and `.nvlop` tasklet factory targeting **SM120** (RTX 5090 / RTX PRO 6000), **SM103a** (B300 SXM6), **SM100a** (B200), and **SM121a** (GB10), with Day-1 architecture onboarding for **SM107** (Vera Rubin) via `harvest-laws`.

The runtime core (`dependencies = []`) runs in **100% pure Python 3.11+ standard library**. Binary `.cubin` assembly, disassembly, symbolic register allocation, and formal legality checks delegate to the optional `cubit` PyO3 v2 backend rather than re-implementing ELF/ISA parsers in Python.

---

## 1. Design Principles & Ecosystem Boundaries

`sasskit` follows an **Untrusted Optimizer + Trusted Verifier** separation:

- **Zero hand-rolled ELF/ISA surgery on `.text`:** Binary transforms operate on frozen SASS IR (`disassemble_frozen -> IR transform -> asm_template / asm_standalone`), never byte-patching `.text` in place or inserting trampoline branches.
- **Fail-closed before touching the GPU:** Every candidate must pass Gate 0 (assembly with `0` OPEX and `0` off-grid register errors) and Gate 1 (formal scoreboard/flow legality diff + RD8/RD9 P0 silicon soundness + opaque `__raw__` barrier/order immutability) before entering GPU benchmarking.
- **Data-driven silicon laws:** Architecture thresholds live in declarative TOML (`rules/sm120_laws.toml`, `rules/sm103a_laws.toml`, `rules/schema_harvest.toml`) and calibrated JSON weights (`rules/models/`), enabling Day-1 onboarding of new SM generations.
- **Dual deployment modes:** Works completely standalone on any local Blackwell workstation or integrated with optional runtime verifiers (`nvl-verify`) and isolated benchmarking daemons.

```text
  .cubin / .o / .so / .fatbin / .whl / .nvlop / .sass
                          │
                          ▼
   ┌────────────────────────────────────────────────┐
   │  sasskit.audit  (38-rule RD1–RD9 AuditEngine)  │
   │  -> AuditReport (JSON/MD/terminal) + AuditPlan │
   └──────────────────────┬─────────────────────────┘
                          ▼
   ┌────────────────────────────────────────────────┐
   │  sasskit.rewrite  (14 deterministic passes)    │
   │  -> NOP scavenging + Gate 0/1 atomic rollback  │
   └──────────────────────┬─────────────────────────┘
                          ▼
   ┌────────────────────────────────────────────────┐
   │  sasskit.tune  (4-Gate CertificationFunnel)    │
   │  - Stage 1 : SchedConfig + RA + Track I + R2   │
   │  - Stage 2 : 5-bucket M4.7 window search       │
   │  - Gate 2  : sasskit.physics TDP/DVFS triage   │
   │  - Gate 3  : Counter-ordered AB/BA + 3x exact  │
   └──────────────────────┬─────────────────────────┘
                          ▼
   ┌────────────────────────────────────────────────┐
   │  Deployment & Packaging                        │
   │  - patch / compose_multi_kernel_cubin          │
   │  - ArtifactStore + LD_PRELOAD libsasskit_hook  │
   │  - build-nvlop (V1–V6 repair + Ed25519 sign)   │
   └────────────────────────────────────────────────┘
```

---

## 2. Static Silicon-Law Auditor (`sasskit.audit`)

`AuditEngine` executes **38 deterministic offline rules** across waves **RD1–RD9** loaded from `rules/sm120_laws.toml` and `rules/sm103a_laws.toml`, outputting an `AuditReport` (terminal, JSON, or Markdown) and an actionable `AuditPlan` (hot windows, recommended passes, and scheduler presets).

| Family | Rule Range | Key Silicon Hazards & Opportunities |
|---|---|---|
| **Common (`rules_common.py`)** | `COM-001`..`COM-018` | Register-file occupancy cliffs, spill cliffs, stall floor & `MOV` pipe-flip latency violations, 6-entry zero-write-snoop `.reuse` RFC verifier, OPEX (`Y=1` with `S>=12`), `[Wx:Y:S01] -> [Bx]` barrier arming, `DEPBAR.LE S>=4` / `R2UR` Stage-0 / `LDGSTS.BYPASS` WAW soundness, async proxy fences (`FENCE.VIEW.ASYNC.S`), `IMAD.WIDE` bank parity & quad-UR alignment, non-FTZ `ex2.approx` wrappers, PDL pre-exit redundant fences. |
| **SM120 / GB202 (`rules_sm120.py`)** | `S120-001`..`S120-007` | ALU Port-B overload (`LOP3`/`PRMT` balancing), missing `.ENL2` cache policy, streaming `L2::evict_first`, warp-specialized `HMMA` yield polarization, `SHFL || FFMA` lock-in, `STG.CS` GDDR7 spill hazards, instruction-cache footprint pressure. |
| **SM103a / B300 (`rules_sm103a.py`)** | `S103-001`..`S103-013` | `FFMA2 x {IMAD, HFMA2}` `d=1` anti-pairing, `FFMA2` 6-read RF port wall (`UR` hoist), softmax `MUFU.EX2` pacing, `LDTM`/`STTM` `16x256b` cliffs, `CREDUX` reduction fusion, `STS.128` 7/8 throttle, 32 KiB I$ budget, `L2::64B`, hoisted barrier above `STTM`, `tcgen05` `UR/UP` 5-tier latency & `[Y=1, S12..S15]` collapse. |

---

## 3. Deterministic Rewriter (`sasskit.rewrite`)

`RewritePipeline` composes **14 deterministic SASS-to-SASS passes** with **Gate 0 + Gate 1 atomic rollback** after every pass (if a pass introduces an encoding error, legality regression, or RD8/RD9 P0 soundness violation, the pipeline restores the pre-pass IR cleanly) and **prologue/site NOP scavenging** (`scavenge_nops_before_insn` / `scavenge_or_insert_before_insn`) to inject uniform descriptors without shifting `CALL`/`RET` offsets.

### Core & Architecture Passes (9)
1. `reuse-inject` — Legal `.reuse` injection with `Y=1` enforcement and 6-entry zero-write-snoop RFC + `LDS.128` `h0->h1` guards.
2. `ws-yield-polarize` — Yield polarization (`Y=1` on `HMMA`, `Y=0` on ALU) for warp-specialized CTAs.
3. `sm120-shfl-ffma-y0[:s2]` — Breaks SM120 `SHFL || FFMA` lock-in by clearing `Y=0` (and optional `S02` pacing).
4. `l2-policy:{evict-first,evict-first-wide,selective-stream,selective-stream0,selective-stream1,evict-normal,evict-last,evict-unchanged,fix-enl2}` — Rewrites `desc[UR]` L2 cache policy descriptors (`0x12f00000` `evict_first`, selective dual-stream TC A/B eviction, `.ENL2` restoration).
5. `sm120-port-balance` — Offloads SM120 Port-B pressure (`LOP3 -> SGXT.U32`, `PRMT -> HADD2`).
6. `b300-ffma2-ur` — Hoists loop-invariant `FFMA2` operands to uniform registers (`UR`) to relieve the 6-read RF wall.
7. `b300-credux` — Fuses 5-stage `SHFL.BFLY + FMNMX` warp reductions into `CREDUX`.
8. `reg-rescue` — Trampoline-free register pressure reduction via `cubit ra`, `R -> UR` promotion, and safe reverse-LICM.
9. `coexec-polite` — Composite cache/store-politeness pass for multi-tenant spatial co-execution.

### Peephole & Track I Offload/Recolor Passes (5)
10. `fhfma-peephole` — Native FP16/BF16-to-FP32 unpack + `FFMA` fusion (including `IMAD.SHL.U32` patterns).
11. `udp-offload[:{32,64,ustride}]` — Uniform datapath (`UDP`) offload with NOP scavenging and dep-table latency verification.
12. `ldcu-offload[:{32,64,both}]` — Constant-memory `LDC -> LDCU` uniform offload.
13. `bank-parity` — `IMAD.WIDE` `EE/OO -> EO` and 3-same-bank `FFMA` register bank recoloring within `.regcount`.
14. `pred-to-bra` — RD8 Front U `@P -> @!P BRA` conversion for `L >= 4` predicated blocks.

---

## 4. Pure-Stdlib Physics Engine (`sasskit.physics`)

`sasskit.physics` provides zero-dependency (`stdlib`-only) silicon performance, power/DVFS, dispatch, and metrology modeling:

- **`features.py`:** Extracts 5-family instruction/microarchitecture features (ALU/Port-B/UDP/XU/LSU/TC pipe mix, dynamic energy per warp `pJ/warp`, bank-conflict & URF quad costs, Blackwell occupancy & shadow-register accounting, B300 `tcgen05` transpose gate).
- **`model.py`:** Implements `CycleOnlyPredictor`, `AdditiveEnergyPredictor`, `PhysicsDVFSPredictor`, `GovernorStateModelV2`, and `PairwiseLearnedPredictor` backed by calibrated JSON models in `rules/models/calibrated_hybrid_sm120.json` (400 W SM120) and `rules/models/calibrated_hybrid_b300.json` (1,100 W B300). Optional `numpy` is only required when refitting/training models (`pip install -e ".[physics-train]"`).
- **`dispatch.py` (`sasskit graph`):** Track G empirical multi-kernel dispatch latency model evaluating `Eager`, `CUDA Graph`, `PDL_Prog`, `PDL_LaunchOrd`, and `Persistent` execution plans, including CUDA Graph update overhead (`t_graph_update_ms`) and L1/SMEM carveout-mismatch CTA piling advisories (`pdl_boundary_penalty_and_advice`).
- **`metrology.py`:** Exact pure-Python Student's `t` critical values & two-sided `p`-values, paired log-contrast analysis (`CI95`), block bootstrap CIs, and Holm-Bonferroni family-wise error control.

---

## 5. 4-Gate Certified Tuner (`sasskit.certify` & `sasskit.tune`)

`TuneOrchestrator` coordinates a multi-stage search strictly filtered by `CertificationFunnel`:

1. **Gate 0 — Assemble (`gate0_assemble`):** Compiles candidate SASS via `cubit.asm_template` / `cubit.asm_standalone` with fail-closed `.nv.info` relocation and `CALL`/`RET` PC-offset shift guards.
2. **Gate 1 — Formal Legality & Soundness (`gate1_legality`):** Runs `cubit.legality_report(flow=True)` + `legality_diff` against the baseline seed, enforces RD8/RD9 P0 silicon soundness (OPEX, `R2UR -> Stage-0`, `[Wx:Y:S01] -> [Bx]`, `DEPBAR.LE`), and forbids barrier/order mutations when opaque `__raw__` words are present.
3. **Gate 2 — Cost & Physics Triage (`gate2_cost_triage`):** Deduplicates candidates by `.text` SHA-256 and ranks survivors via `cubit` cost tables and/or native `sasskit.physics` (`--physics-model physics|hybrid`).
4. **Gate 3 — Silicon AB/BA Certification (`gate3_silicon`):** Runs counter-ordered AB/BA pairs with VRM warmup, cold-L2 flushing, `3x` SHA-256 bit-exact determinism checks, and Student's `t` (`p < 0.01`) acceptance criteria.

### Search Stages & Executors
- **Stage 1 (`portfolio.py`):** Multithreaded `SchedConfig` + RA portfolio, Stage 1b Track I deterministic rewrites, and Round 2 compositional synthesis across top survivors.
- **Stage 2 (`window_search.py`):** M4.7 replay window search (`beam` or simulated annealing `sa`) maintaining a **5-bucket physical diversity** frontier (`min_cycle`, `min_bank_conflict`, `max_interleave`, `max_locality`, `min_power_burst`).
- **Family-Diversified Gate 3 Queue (`orchestrator.py`):** Round-robin interleaving across optimization families so a single noisy family cannot starve the silicon evaluation budget.
- **Executors (`bench_local.py`, `bench_zoneb.py`):**
  - `CudaDriverBenchExecutor` (direct CUDA Driver API with Triton companion `.json`/`.ttir` auto-discovery),
  - `SubprocessBenchExecutor` / `PersistentSubprocessBenchExecutor` (line-delimited JSON-RPC daemon),
  - `DualProcessSoBenchExecutor` + `run_so_bench_daemon_loop` (benchmarks `orig.so` vs patched `cand.so` in two isolated OS processes to avoid `libcudart` static-fatbin `dlopen` collisions),
  - `ZoneBBenchExecutor` (optional isolated SM-slice benchmarking over Unix-socket IPC).

---

## 6. Symbolic Forge, Binary Surgery & Runtime Deployment

- **Hot-Loop Forge (`sasskit.forge`):** `extract_hot_loop_contract` extracts live-in/live-out/clobbered register contracts and loop templates from CFG/liveness (with pure-Python offline fallback); `SymbolicRegs` + `compile_symbolic_sass` lowers symbolic SASS through `cubit ra --mode full`; `ForgeEngineV2` iterates with structured audit + AB/BA feedback.
- **Static Binary Surgeon (`sasskit.backend.patcher`):**
  - `patch_binary` replaces cubins by exact SHA-256 inside raw `.cubin`, host ELF64 `.o`/`.so` (preserving `ET_DYN` `PT_LOAD` page alignment with in-place zlib fatbin fallback), `.fatbin`, and Python `.whl` archives with round-trip verification.
  - `compose_multi_kernel_cubin` merges multiple independently certified kernel symbols into a single verified cubin.
- **Content-Addressed Registry & C11 `LD_PRELOAD` Hook (`sasskit.store`, `csrc/libsasskit_hook.c`):**
  - `ArtifactStore` stores original/optimized cubin blobs, certificates, and an atomic `index.tsv` lookup table keyed by `(orig_sha256, arch, sm_slice)`.
  - `libsasskit_hook.so` is a standalone C11 shared library (`-std=c11 -O2 -Wall -Wextra -Werror`, built-in FIPS-180-4 SHA-256, zero OpenSSL/libcuda `DT_NEEDED`) intercepting `cuModuleLoad*`, `cuLibraryLoad*`, `cuGetProcAddress*`, `dlsym(libcuda)`, and `cudaGetDriverEntryPoint*` in `record` (capture) or `apply` (in-memory hot-swap) mode.
- **Optional Runtime Verifier & Fleet Tooling (`sasskit.nvlop`, `sasskit.deploy`):**
  - `build-nvlop` lowers `EXIT -> RET`, enforces constant-bank whitelists, iteratively repairs V1–V6 rules against an external `nvl-verify --daemon`, and signs/verifies RFC 8032 Ed25519 `.nvlop` tasklet packages.
  - `fleet-watch` parses 32-byte Flight Recorder rings + captured store logs into a prioritized nightly tuning manifest.
  - `harvest-laws` validates SHA-256 integrity on hardware discovery profiles (`nvl-harvest`) and emits architecture `<arch>_laws.toml` files (e.g., Day-1 `sm_107` Vera Rubin onboarding).
