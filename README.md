# sasskit v2

**Post-compilation Blackwell SASS auditor, 14-pass deterministic rewriter, TDP/DVFS physics engine (`sasskit.physics`), 4-gate certified tuner, and MegaVM `.nvlop` tasklet factory.**

**[ISA Databases (`blackwell-isa`) →](https://github.com/kacper-daftcode/blackwell-isa)** · **[Assembler & Verifier (`cubit`) →](https://github.com/kacper-daftcode/cubit)** · **[Inference Stack (`vLLM-Moet`) →](https://github.com/kacper-daftcode/vLLM-Moet)** · **[Silicon Writeups (`blackwellsmatter.com`) →](https://blackwellsmatter.com)**

`sasskit` v2 inspects, rewrites, models, tunes, certifies, and deploys compiled NVIDIA Blackwell GPU binaries (`.cubin`, `.o`, `.so`, `.fatbin`, `.whl`, `.nvlop`, and frozen `.sass`) *after* `ptxas`, targeting **SM120** (RTX 5090 / RTX PRO 6000), **SM103a** (B300 SXM6), **SM100a** (B200), and **SM121a** (GB10), with Day-1 data-driven onboarding for **SM107** (Vera Rubin) via `nvl-harvest`.

The entire runtime core — including the consolidated **`sasskit.physics`** TDP/DVFS predictor, exact Student's `t` + Holm-Bonferroni metrology, and Track G multi-kernel graph/PDL dispatch model — runs in **100% pure Python 3.11+ standard library** (`dependencies = []`, zero `numpy` at inference time).

### Verified on Blackwell Silicon (SM120 RTX PRO 6000 & HGX B300)

- **Production CUDA C++ & Triton LLM Certification (`SM120` RTX PRO 6000, 128 MiB cold-L2, `>=13/15` AB/BA, Student's `t` `p < 0.01`, `3×` SHA-256 bit-exact):**
  - **`vllm_moet_bf16_replica_gemm_sm120.so` (15-kernel composite cubin):** **`+21.22%` (`1.269×`)** on `chain_ring_M8` (`99.33 → 78.25 µs`), **`+20.63%`** on `chain_ring_pdl_M8`, **`+11.50%`** on `chain_pdl_M8`, **`+10.20%`** on `chain_ring_pdl_M16`, **`+8.83%`** on `chain_ring_M16`, **`+7.82%`** on `chain_M16`, **`+7.43%`** on `chain_pdl_M16`, **`+6.85%`** on `chain_M8`, **`+4.92%`** on `split_pbf16_M8`, **`+4.47%`** on `split_M8`, **`+3.97%`** on `spread_M16`, plus 4 additional `split`/`spread` PDL/PBF16 variants (`+1.21%..+2.40%`), all `15/15` wins with **0 bit diffs**.
  - **`dsv4_topk_pdl_verify.so` (DeepSeek-V4 MoE Router Top-K):** **`+6.80%`** via Stage 2 M4.7 window replay (`13/15`, `p = 1.12e-3`, 0 bit diffs).
  - **Triton 3.7 LLM Kernels:** **`+4.68%`** FP16 decode GEMV (`16384×5120`), **`+3.81%`** FP8 E4M3 TC GEMM (`4096³`, `639.1 → 664.4 TFLOPS`), **`+3.41%`** FP8 E4M3 TC GEMM (`8192³` @ 400 W TDP, `703.7 → 728.5 TFLOPS`), **`+3.51%`** fused poly softmax, **`+2.69%`** BF16 decode GEMV (`28672×5120`), **`+16.96%`** `sample_recovered_tokens_kernel` — all `15/15` bit-exact.
- **Zero-Code Runtime Hot-Swap (`libsasskit_hook.so` on `SM120`):** Pure C11 `LD_PRELOAD` interceptor (`-Wall -Wextra -Werror`, built-in FIPS-180-4 SHA-256, zero external deps) capturing unmodified cubins in `record` mode and transparently swapping replacements in memory in `apply` mode with zero disk edits.
- **Production Binary Surgery & MegaVM `.nvlop` Factory:** `DualProcessSoBenchExecutor` eliminates `libcudart` static-fatbin `dlopen` collisions when benchmarking patched CUDA C++ `.so` extensions; `compose_multi_kernel_cubin` splices multiple certified kernel symbols into one verified cubin; `NvlopFixer` repairs V1–V6 violations against `nvl-verify --daemon` and signs RFC 8032 Ed25519 `.nvlop` packages.
- **309 automated tests** across offline pure-stdlib, `sasskit.physics` & Track I parity, RD8 & RD9 silicon-law soundness, live `cubit`, live `nvl-verify`, and full 10-subcommand CLI end-to-end suites.

## Ecosystem Architecture

`sasskit` v2 operates strictly outside the Trusted Computing Base (TCB), closing the **Untrusted Optimizer + Trusted Verifier** loop across the Blackwell stack:

```text
                       +-----------------------------------------------+
                       |   Compiled Binaries / Frozen SASS / PTX       |
                       |   (.cubin | .o | .so | .whl | .nvlop)         |
                       +-----------------------+-----------------------+
                                               |
        +--------------------------------------+--------------------------------------+
        |                                      v                                      |
        |                 +-----------------------------------------+                 |
        |                 |             sasskit v2 CLI              |                 |
        |                 +-----------------------------------------+                 |
        |                 | audit        (38 RD1-RD9 silicon rules) |                 |
        |                 | rewrite      (14 deterministic passes)  |                 |
        |                 | tune         (Physics Gate 2 + Stage1/2)|                 |
        |                 | graph        (Track G PDL/Graph model)  |                 |
        |                 | forge        (extract + symbolic RA)    |                 |
        |                 | build-nvlop  (V1-V6 repair + Ed25519)   |                 |
        |                 | patch / store / fleet-watch / harvest   |                 |
        |                 +-------+------------+------------+-------+                 |
        |                         |            |            |                         |
        v                         v            v            v                         |
+---------------+      +------------------+  +--------+  +---------------------+      |
|    mercury    |      |  blackwell-isa   |  |  CUDA  |  | nvl-verify + NVL-os |      |
|  (optional    |      |    / cubit v2    |  | Driver |  | - <1ms V1-V6 daemon |      |
| PTX seed gen) |      | - asm/disasm     |  |  API   |  | - Ed25519 .nvlop    |      |
+---------------+      | - ra --full      |  | (local |  | - Zone B GreenCtx   |      |
                       | - keep_barriers  |  | & dual |  | - Flight Recorder   |      |
                       | - legality_diff  |  |  proc  |  | - nvl-harvest Day1  |      |
                       | - RD8/RD9 guards |  | AB/BA) |  +----------+----------+      |
                       +------------------+  +--------+             |                 |
                                                                    |                 |
                       +--------------------------------------------+                 |
                       |  Deployment: static `patch` / `compose_multi_kernel_cubin` | |
                       |  `ArtifactStore` + `LD_PRELOAD=libsasskit_hook.so` | RCU     |
                       +--------------------------------------------------------------+
```

### Ecosystem Fit

- **[`blackwell-isa`](https://github.com/kacper-daftcode/blackwell-isa) / [`cubit`](https://github.com/kacper-daftcode/cubit)** — canonical 128-bit ISA databases (`166,153` variants across SM120 / SM103a / SM100a / SM121a), deterministic assembler (`asm_template` / `asm_standalone`), disassembler (`disassemble_frozen`), symbolic RA (`ra --mode full`), barrier-preserving scheduler (`keep_barriers`), RD8/RD9 yield guardrails (`R2UR -> Stage-0 Y=0`, `S>=12 Y=0`), CFG/liveness analysis, and formal legality oracle (`legality_report(flow=True)` / `legality_diff`).
- **[`sasskit`](https://github.com/kacper-daftcode/sasskit) v2 (this repo)** — 38-rule RD1–RD9 static silicon-law auditor (`audit`), 14 deterministic passes with Gate 0 + Gate 1 atomic rollback (`rewrite`), built-in pure-stdlib **`sasskit.physics`** TDP/DVFS predictor + exact Student's `t` metrology + Track G graph/PDL model (`graph`), 4-gate certified tuner with 5-bucket physical diversity beam search, 2-round compositional synthesis, and Family-Diversified Gate 3 queueing (`tune`), dual-process `.so` AB/BA certification (`DualProcessSoBenchExecutor`), multi-kernel composite cubin splicing (`compose_multi_kernel_cubin`), MegaVM `.nvlop` builder (`build-nvlop`), hot-loop extractor (`forge`), static fatbin surgeon (`patch`), content-addressed registry + C11 `LD_PRELOAD` hook (`store` / `libsasskit_hook.so`), fleet telemetry queue (`fleet-watch`), and Day-1 architecture onboarding (`harvest-laws`).
- **`nvl-verify` / `NVL-os` (optional runtime verifier & scheduler integration)** — `<1 ms` persistent GPU-eBPF verifier (`V1–V6`), RFC 8032 Ed25519 `.nvlop` signing/verification, `nvl-trayd` Unix-socket IPC (`Zone B` isolated AB/BA execution & `Zone A` P0 `p99 ITL` guard), lock-free MegaVM Flight Recorder, and `nvl-harvest` Day-1 calibration profiles.
- **[`vLLM-Moet`](https://github.com/kacper-daftcode/vLLM-Moet)** — production Blackwell LLM inference stacks applying `sasskit` Gate 0+1+3 binary patching to NemoChonk-Flash and DeepSeek-V4.1-Flash extensions.

## Installation

`sasskit` v2 has a **100% pure Python 3.11+ standard-library core** (`dependencies = []`). Install `cubit` (PyO3 v2 wheel) in the same environment for binary cubin assembly/disassembly and legality verification.

```bash
# Editable install into your virtual environment
git clone https://github.com/kacper-daftcode/sasskit.git && cd sasskit
uv pip install --no-deps -e .

# Optional extras:
#   compression    -> zstd/lz4 compressed fatbins
#   physics-train  -> numpy for refitting/training sasskit.physics models
#   lab            -> numpy + nvidia-ml-py telemetry/analysis tooling
#   dev            -> pytest + pytest-cov test suite
uv pip install -e ".[compression]"
uv pip install -e ".[physics-train]"
uv pip install -e ".[lab]"
uv pip install -e ".[dev]"
```

### Building `libsasskit_hook.so`

`csrc/libsasskit_hook.c` is a standalone C11 `LD_PRELOAD` CUDA Driver API interceptor (`cuModuleLoad`, `cuModuleLoadData*`, `cuModuleLoadFatBinary`, `cuLibraryLoadData`, `cuLibraryLoadFromFile`, `cuGetProcAddress*`) with built-in FIPS-180-4 SHA-256 and zero external library dependencies beyond `-ldl -lpthread`:

```bash
make -C csrc
# Produces: build/libsasskit_hook.so
```

Runtime usage with `ArtifactStore`:

```bash
# Capture unmodified cubins from any PyTorch / vLLM / CUDA binary
LD_PRELOAD=build/libsasskit_hook.so SASSKIT_MODE=record SASSKIT_STORE=/var/lib/sasskit python app.py

# Transparently hot-swap certified optimized cubins at module load time
LD_PRELOAD=build/libsasskit_hook.so SASSKIT_MODE=apply  SASSKIT_STORE=/var/lib/sasskit python app.py
```

## CLI Quick Start

All **10 subcommands** are exposed through the unified `sasskit` CLI (`sasskit --help` or `python -m sasskit --help`):

### 1. `audit` — Static 38-Rule RD1–RD9 Silicon-Law X-Ray (100% CPU Offline)

Covers `COM-001..018` (including zero-write-snoop RFC, `[Wx:Y:S01]->[Bx]`, `DEPBAR.LE S>=4`, `R2UR` Stage-0, `LDGSTS.BYPASS` WAW, non-FTZ `ex2.approx` wrappers, PDL pre-exit redundant fences), `S120-001..007` (Port-B overload, missing `.ENL2`, streaming `evict_first`, `HMMA` yield polarization, `SHFL || FFMA` lock-in, `STG.CS` GDDR7 spill), and `S103-001..013` (`FFMA2` anti-pairing & RF wall, TMEM cliffs, `CREDUX`, `STS.128` 7/8 throttle, 32 KB I$, `L2::64B`, `tcgen05` `UR/UP` 5-tier latency & `[Y=1, S12..S15]` collapse):

```bash
sasskit audit kernel.frozen.sass --arch sm_103a
sasskit audit libflash_mla.so --arch auto --json audit.json --markdown audit.md
sasskit audit kernel.cubin -k fwd_k512 --fail-on high
```

### 2. `rewrite` — 14 Deterministic SASS-to-SASS Passes (Gate 0 + Gate 1 Atomic Rollback)

Available passes:
- **Core & Architecture Passes (9):** `reuse-inject`, `ws-yield-polarize`, `sm120-shfl-ffma-y0[:s2]`, `l2-policy:{evict-first,evict-first-wide,selective-stream,selective-stream0,selective-stream1,evict-normal,evict-last,evict-unchanged,fix-enl2}`, `sm120-port-balance`, `b300-ffma2-ur`, `b300-credux`, `reg-rescue`, `coexec-polite`.
- **Peephole & Track I Offload/Recolor Passes (5):** `fhfma-peephole` (FP16/BF16→FP32 unpack+FFMA fusion, incl. B300 `ptxas 13.3` `IMAD.SHL.U32`), `udp-offload[:{32,64,ustride}]` (uniform datapath offload with NOP scavenging), `ldcu-offload[:{32,64,both}]` (`LDC` → `LDCU` constant offload), `bank-parity` (`IMAD.WIDE EE/OO → EO` & 3-same-bank `FFMA` recoloring within `.regcount`), `pred-to-bra` (RD8 Front U `@P → @!P BRA` for `L >= 4` blocks).

```bash
sasskit rewrite kernel.frozen.sass --arch sm_120 --passes reuse-inject,l2-policy:selective-stream1 -o opt.sass --json
sasskit rewrite kernel.cubin -k fwd_k512 --profile b300_attn_tcgen05 -o fwd_k512.opt.cubin
```

### 3. `tune` — Physics-Guided Two-Stage Certified Search (`sasskit.physics` + Stage 1/2 + Gate 3 AB/BA)

Combines native **`sasskit.physics`** Gate 2 triage (calibrated SM120 400 W and B300 1,100 W hybrid TDP/DVFS models in `rules/models/`), Stage 1 `SchedConfig`+RA portfolio + Stage 1b Track I passes + Round 2 compositional synthesis + Stage 2 5-bucket physical diversity M4.7 window search (`min_cycle`, `min_bank_conflict`, `max_interleave`, `max_locality`, `min_power_burst`), Family-Diversified round-robin Gate 3 queueing, and exact Student's `t` (`p < 0.01`, `CI95 < 0`) + `3×` bit-exact SHA-256 silicon certification:

```bash
# CPU-only Stage 1 portfolio + native sasskit.physics hybrid triage
sasskit tune kernel.cubin -k fwd_k512 --arch sm_103a --physics-model hybrid \
    --executor cpu-only --top-k 8 -o best.cubin --cert cert.json

# Full Stage 1 + Stage 2 M4.7 window replay with local benchmark harness
sasskit tune kernel.cubin -k fwd_k512 --physics-model hybrid --executor local \
    --bench-cmd "python bench.py {cubin} {kernel}" --power-mode power-cap --stage2 \
    -o best.cubin --cert cert.json

# Isolated NVL-os Zone B execution over nvl-trayd Unix socket (GreenCtx SM slice)
sasskit tune kernel.cubin -k fwd_k512 --executor zone-b --trayd-sock /run/nvl-trayd.sock \
    --sm-slice 32 --bench-cmd "nvl-bench {cubin} --kernel {kernel}" -o best.cubin --cert cert.json
```

For compiled CUDA C++ `.so` extensions, use `sasskit.certify.DualProcessSoBenchExecutor` + `run_so_bench_daemon_loop` to benchmark `orig.so` vs patched `cand.so` in two separate persistent OS processes (preventing `libcudart` static-fatbin collisions), and `sasskit.backend.patcher.compose_multi_kernel_cubin` to merge multiple certified kernel symbols into a single super-cubin.

### 4. `graph` — Track G Multi-Kernel Dispatch, CUDA Graph Update & PDL Sequence Planner

Empirical RD9 (#030) dispatch latency model (`2.45%` B300 / `3.02%` SM120 OOD MAPE) for evaluating `Eager`, `CUDA Graph`, `PDL_Prog`, `PDL_LaunchOrd`, and `Persistent MegaVM` sequences including L1/SMEM carveout-mismatch CTA piling advice:

```bash
sasskit graph --arch sm_120 --kernels 64 --grid 188 --smem-bytes 0,49152
sasskit graph --arch sm_103a --kernels 64 --grid 148 --update-nodes 64 --json
```

### 5. `build-nvlop` — MegaVM `.nvlop` Tasklet Factory (Lower → V1–V6 Repair → Ed25519 Sign & Verify)

```bash
sasskit build-nvlop tasklet.sass --name op_tcgen05_gemm_v1 --arch sm_103a \
    --max-regs 168 --ret-mode abs --sign-key signing_key.json -o op_tcgen05_gemm_v1.nvlop

sasskit build-nvlop op_gemm.cubin --symbol op_tcgen05_gemm_v1 --arch sm_103a \
    --strict-tma-sfi --trayd-sock /run/nvl-trayd.sock -o op_tcgen05_gemm_v1.nvlop
```

### 6. `forge` — Hot-Loop Contract Extraction & Symbolic SASS Compilation

```bash
sasskit forge extract kernel.frozen.sass -k sparse_mla_prefill_v41 --loop 0 -o spec.json
sasskit forge compile kernel.sym.sass --arch sm_120 -o kernel.sm120.cubin
sasskit forge compile kernel.sym.sass --arch sm_120 --no-share -o kernel.noshare.cubin
```

### 7. `patch` — Static Binary Surgeon (`.cubin` / `.o` / `.so` / `.fatbin` / `.whl`)

```bash
sasskit patch libapp.so --replace orig.cubin=opt.cubin -o libapp.opt.so
sasskit patch pkg-1.0-cp312-linux_x86_64.whl --replace <orig_sha256>=opt.cubin -o pkg.opt.whl
```

### 8. `store` — Content-Addressed Artifact Registry & Hook Captures

```bash
sasskit store register orig.cubin opt.cubin --store /var/lib/sasskit \
    --arch sm_120 --kernel fwd_k512 --sm-slice 0 --cert cert.json
sasskit store list     --store /var/lib/sasskit
sasskit store verify   --store /var/lib/sasskit
sasskit store captured --store /var/lib/sasskit
```

### 9. `fleet-watch` — MegaVM Flight Recorder & Capture Store → Zone B Nightly Queue

```bash
sasskit fleet-watch --flight-ring flight_ring.bin --store /var/lib/sasskit \
    --arch sm_103a --max-items 10 -o nightly_queue.json
```

### 10. `harvest-laws` — Day-1 Architecture Onboarding (`nvl-harvest` → `<arch>_laws.toml`)

```bash
sasskit harvest-laws nvl_harvest_sm103a_profile.json -o sm103a_derived.toml
sasskit harvest-laws nvl_harvest_sm107_profile.json -o rules/sm107_laws.toml --json sm107_laws.json
```

## Repository Layout

```text
sasskit/
├── csrc/
│   ├── Makefile                    # Builds build/libsasskit_hook.so (-std=c11 -O2 -Wall -Wextra -Werror)
│   └── libsasskit_hook.c           # Zero-dependency LD_PRELOAD CUDA Driver API hook (record / apply)
├── rules/
│   ├── sm120_laws.toml             # Declarative GB202 RD1-RD9 silicon-law thresholds
│   ├── sm103a_laws.toml            # Declarative B300 RD1-RD9 silicon-law thresholds
│   ├── schema_harvest.toml         # Day-1 nvl-harvest -> arch laws derivation rules
│   ├── models/                     # Calibrated hybrid TDP/DVFS weights (sm120 + b300 JSON)
│   └── profiles/                   # Preset profiles (sm120_llm_decode, sm120_crypto_int,
│                                   #   b300_attn_tcgen05, b300_coexec_polite, b300_megavm_nvlop)
├── src/sasskit/
│   ├── audit/                      # 38-rule AuditEngine (COM-001..018, S120-001..007, S103-001..013)
│   ├── backend/                    # cubit_bridge, fatbin, patcher (+ compose_multi_kernel_cubin), mercury, nvl
│   ├── certify/                    # 4-gate CertificationFunnel, correctness, bench_local (+ DualProcessSoBenchExecutor), bench_zoneb
│   ├── deploy/                     # fleet_watch (Flight Recorder + store), harvest (Day-1 laws)
│   ├── forge/                      # extract (HotLoopContract), symbolic (SymbolicRegs), loop (ForgeEngineV2)
│   ├── ir/                         # Frozen SASS IR, CFG/natural loops, windows, semantic diff
│   ├── nvlop/                      # builder (ABI lowering), fixer (V1-V6 repair loop), canary (Ed25519)
│   ├── physics/                    # Pure-stdlib 5-family features, hybrid SM120/B300 DVFS/TDP model, Track G dispatch, Student's t metrology
│   ├── rewrite/                    # RewritePipeline + 14 deterministic passes (+ NOP scavenging)
│   ├── store/                      # ArtifactStore (content-addressed blobs, certs, atomic index.tsv)
│   ├── tune/                       # Stage 1 portfolio (+ RD8 P0 repair), Stage 2 5-bucket M4.7 search, TuneOrchestrator (+ family-diversified Gate 3)
│   └── cli.py                      # Unified 10-subcommand `sasskit` CLI
└── tests/                          # 309 tests (offline stdlib, physics/Track I, RD8/RD9 laws, live cubit, CLI E2E)
```

## Running Tests

```bash
# Pure-stdlib offline + live cubit suite (309 tests, zero numpy required)
CUDA_VISIBLE_DEVICES="" pytest tests -v

# Including live SM120 GPU tests pinned to an idle card
CUDA_VISIBLE_DEVICES=0 pytest tests -v
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the complete architecture specification and [`CHANGELOG.md`](CHANGELOG.md) for release notes. Legacy v0.1 is archived at tag `v0.1-legacy`.

## License

MIT
