# sasskit v2

**Post-compilation Blackwell SASS auditor, deterministic rewriter, certified tuner, and MegaVM `.nvlop` tasklet factory.**

**[ISA Databases (`blackwell-isa`) →](https://github.com/kacper-daftcode/blackwell-isa)** · **[Assembler & Verifier (`cubit`) →](https://github.com/kacper-daftcode/cubit)** · **[Silicon Writeups (`blackwellsmatter.com`) →](https://blackwellsmatter.com)**

`sasskit` v2 inspects, rewrites, tunes, certifies, and deploys compiled NVIDIA Blackwell GPU binaries (`.cubin`, `.o`, `.so`, `.fatbin`, `.whl`, `.nvlop`, and frozen `.sass`) *after* `ptxas`, targeting **SM120** (RTX 5090 / RTX PRO 6000), **SM103a** (B300 SXM6), **SM100a** (B200), and **SM121a** (GB10), with Day-1 data-driven onboarding for **SM107** (Vera Rubin) via `nvl-harvest`.

### Verified on Blackwell Silicon
- **4-Gate Certified Tuning (`SM120` RTX PRO 6000):** End-to-end Gate 0 (assemble) → Gate 1 (`legality_diff == 0` + `roundtrip_strict`) → Gate 2 (cost-model triage) → Gate 3 (counter-ordered 15-rep AB/BA with 128 MiB cold-L2 flush & >250 µs VRM warmup) achieved **15/15 AB/BA wins (+61.9%, 2.62×)** with **0 bit diffs** and 3× deterministic SHA-256 parity.
- **Zero-Code Runtime Hot-Swap (`libsasskit_hook.so` on `SM120`):** Pure C11 `LD_PRELOAD` interceptor (`-Wall -Wextra -Werror`, built-in FIPS-180-4 SHA-256, zero external deps) verified live on RTX PRO 6000 capturing unmodified cubins in `record` mode and transparently swapping replacements in memory in `apply` mode with zero disk edits.
- **Production SASS Rewriting & MegaVM `.nvlop` Factory:** Live `reuse-inject` + `l2-policy:evict-first` (`UR6=URZ, UR7=0x12f00000`) applied 166 `.reuse` + 17 `evict-first` sites on `attention_v43b.frozen.sass` with **0 rollbacks**; live `NvlopFixer` repaired V1–V6 violations against compiled `nvl-verify --daemon` and produced verified Ed25519 `.nvlop` packages.
- **113 / 113 tests passing** across offline, live `cubit`, live `nvl-verify`, live SM120 GPU, and full 9-subcommand CLI end-to-end suites.

## Ecosystem Architecture

`sasskit` v2 operates strictly outside the Trusted Computing Base (TCB), closing the **Untrusted Optimizer + Trusted Verifier** loop across the Blackwell stack:

```text
                       +-------------------------------------------+
                       |   Compiled Binaries / Frozen SASS / PTX   |
                       |   (.cubin | .o | .so | .whl | .nvlop)     |
                       +---------------------+---------------------+
                                             |
        +------------------------------------+------------------------------------+
        |                                    v                                    |
        |                 +-------------------------------------+                 |
        |                 |            sasskit v2 CLI           |                 |
        |                 +-------------------------------------+                 |
        |                 | audit        (25 silicon-law rules) |                 |
        |                 | rewrite      (9 deterministic passes)|                |
        |                 | tune         (Stage 1 + Stage 2)    |                 |
        |                 | forge        (extract + symbolic RA)|                 |
        |                 | build-nvlop  (V1-V6 repair + sign)  |                 |
        |                 | patch / store / fleet-watch / harvest|                |
        |                 +-----+-------------+-----------+-----+                 |
        |                       |             |           |                       |
        v                       v             v           v                       |
+---------------+      +----------------+  +--------+  +---------------------+    |
|    mercury    |      | blackwell-isa  |  |  CUDA  |  | nvl-verify + NVL-os |    |
|  (optional    |      |   / cubit v2   |  | Driver |  |  - <1ms V1-V6 daemon|    |
| PTX seed gen) |      | - asm/disasm   |  |  API   |  |  - Ed25519 .nvlop   |    |
+---------------+      | - ra --full    |  | (local |  |  - Zone B GreenCtx  |    |
                       | - legality_diff|  | AB/BA) |  |  - Flight Recorder  |    |
                       | - cost_*.json  |  +--------+  |  - nvl-harvest Day1 |    |
                       +----------------+              +----------+----------+    |
                                                                  |               |
                       +------------------------------------------+               |
                       |  Deployment: static `patch` | `ArtifactStore` +          |
                       |  `LD_PRELOAD=libsasskit_hook.so` | MegaVM RCU hot-swap   |
                       +----------------------------------------------------------+
```

### Ecosystem Fit

- **`blackwell-isa` / `cubit`** — deterministic assembler (`asm_template` / `asm_standalone`), disassembler (`disassemble_frozen`), symbolic register allocator (`ra --mode full`), scheduler (`SchedConfig` + M4.7 replay), `prof_cubin`, CFG/liveness analysis, and formal legality oracle (`legality_report(flow=True)` / `legality_diff`).
- **`mercury`** — optional PTX-level seed generator integrated into `TuneOrchestrator` when `mercury.so` and PTX source are present.
- **`sasskit` v2** — 25-rule static silicon-law auditor (`audit`), 9 deterministic passes with Gate 0 + Gate 1 atomic rollback (`rewrite`), 4-gate certified CPU+GPU tuning funnel (`tune`), MegaVM tasklet builder/repair loop/signer (`build-nvlop`), hot-loop contract extractor & symbolic SASS compiler (`forge`), static fatbin surgeon (`patch`), content-addressed registry + C11 `LD_PRELOAD` interceptor (`store` / `libsasskit_hook.so`), fleet telemetry queue (`fleet-watch`), and Day-1 architecture onboarding (`harvest-laws`).
- **`nvl-verify` / `NVL-os`** — `<1 ms` persistent GPU-eBPF verifier (`V1–V6`), RFC 8032 Ed25519 `.nvlop` signing/verification, `nvl-trayd` Unix-socket IPC (`Zone B` isolated AB/BA execution & `Zone A` P0 `p99 ITL` guard), lock-free MegaVM Flight Recorder, and `nvl-harvest` hardware calibration profiles.

## Installation

`sasskit` v2 has a pure Python 3.11+ standard-library core (zero heavy runtime dependencies). Install `cubit` (PyO3 v2 wheel) in the same environment for binary cubin assembly/disassembly and legality verification.

```bash
# Editable install into your virtual environment
git clone https://github.com/kacper-daftcode/sasskit.git && cd sasskit
uv pip install --no-deps -e .

# Optional: compressed fatbin extras (zstd / lz4)
uv pip install -e ".[compression]"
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

All 9 subcommands are exposed through the unified `sasskit` CLI (`sasskit --help` or `python -m sasskit --help`):

### 1. `audit` — Static 25-Rule Silicon-Law X-Ray (100% CPU Offline)

```bash
sasskit audit kernel.frozen.sass --arch sm_103a
sasskit audit libflash_mla.so --arch auto --json audit.json --markdown audit.md
sasskit audit kernel.cubin -k fwd_k512 --fail-on high
```

### 2. `rewrite` — Deterministic SASS-to-SASS Passes (Gate 0 + Gate 1 Atomic Rollback)

```bash
# Apply specific passes (reuse-inject, ws-yield-polarize, sm120-shfl-ffma-y0[:s2],
# l2-policy:{evict-first,evict-normal,evict-last,evict-unchanged,fix-enl2},
# sm120-port-balance, b300-ffma2-ur, b300-credux, reg-rescue, coexec-polite)
sasskit rewrite kernel.frozen.sass --arch sm_120 --passes reuse-inject,l2-policy:evict-first -o opt.sass --json

# Or apply a declarative preset profile from rules/profiles/*.toml
sasskit rewrite kernel.cubin -k fwd_k512 --profile b300_attn_tcgen05 -o fwd_k512.opt.cubin
```

### 3. `tune` — Two-Stage Certified Search (Stage 1 Portfolio + Stage 2 M4.7 Replay + Gate 3 AB/BA)

```bash
# CPU-only Stage 1 portfolio + cost-model triage (writes certification JSON)
sasskit tune kernel.cubin -k fwd_k512 --executor cpu-only --top-k 8 -o best.cubin --cert cert.json

# Full Stage 1 + Stage 2 M4.7 window replay with local benchmark harness
sasskit tune kernel.cubin -k fwd_k512 --executor local --bench-cmd "python bench.py {cubin} {kernel}" \
    --power-mode iso-clock --stage2 -o best.cubin --cert cert.json

# Isolated NVL-os Zone B execution over nvl-trayd Unix socket (GreenCtx SM slice)
sasskit tune kernel.cubin -k fwd_k512 --executor zone-b --trayd-sock /run/nvl-trayd.sock \
    --sm-slice 32 --bench-cmd "nvl-bench {cubin} --kernel {kernel}" -o best.cubin --cert cert.json
```

### 4. `build-nvlop` — MegaVM `.nvlop` Tasklet Factory (Lower -> V1–V6 Repair -> Ed25519 Sign & Verify)

```bash
sasskit build-nvlop tasklet.sass --name op_tcgen05_gemm_v1 --arch sm_103a \
    --max-regs 168 --ret-mode abs --sign-key signing_key.json -o op_tcgen05_gemm_v1.nvlop

# With optional V6 TMA-SFI gate and nvl-trayd VerifyPackage admission
sasskit build-nvlop op_gemm.cubin --symbol op_tcgen05_gemm_v1 --arch sm_103a \
    --strict-tma-sfi --trayd-sock /run/nvl-trayd.sock -o op_tcgen05_gemm_v1.nvlop
```

### 5. `forge` — Hot-Loop Contract Extraction & Symbolic SASS Compilation

```bash
# Extract register/predicate/barrier/TMEM liveness contract and re-assemblable template JSON
sasskit forge extract kernel.frozen.sass -k sparse_mla_prefill_v41 --loop 0 -o spec.json

# Compile symbolic SASS (`cubit ra --mode full` -> standalone/template cubin)
sasskit forge compile kernel.sym.sass --arch sm_120 -o kernel.sm120.cubin
sasskit forge compile kernel.sym.sass --arch sm_120 --no-share -o kernel.noshare.cubin
```

### 6. `patch` — Static Binary Surgeon (`.cubin` / `.o` / `.so` / `.fatbin` / `.whl`)

```bash
# Replace by original cubin file, 64-hex SHA-256, or '*' (single-cubin target)
sasskit patch libapp.so --replace orig.cubin=opt.cubin -o libapp.opt.so
sasskit patch pkg-1.0-cp312-linux_x86_64.whl --replace <orig_sha256>=opt.cubin -o pkg.opt.whl
```

### 7. `store` — Content-Addressed Artifact Registry & Hook Captures

```bash
sasskit store register orig.cubin opt.cubin --store /var/lib/sasskit \
    --arch sm_120 --kernel fwd_k512 --sm-slice 0 --cert cert.json
sasskit store list     --store /var/lib/sasskit
sasskit store verify   --store /var/lib/sasskit
sasskit store captured --store /var/lib/sasskit
```

### 8. `fleet-watch` — MegaVM Flight Recorder & Capture Store -> Zone B Nightly Queue

```bash
sasskit fleet-watch --flight-ring flight_ring.bin --store /var/lib/sasskit \
    --arch sm_103a --max-items 10 -o nightly_queue.json
```

### 9. `harvest-laws` — Day-1 Architecture Onboarding (`nvl-harvest` -> `<arch>_laws.toml`)

```bash
# Fail-closed verifies SHA-256 integrity + Guard PASS before emitting TOML thresholds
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
│   ├── sm120_laws.toml             # Declarative GB202 silicon-law thresholds
│   ├── sm103a_laws.toml            # Declarative B300 silicon-law thresholds
│   ├── schema_harvest.toml         # Day-1 nvl-harvest -> arch laws derivation rules
│   └── profiles/                   # Preset profiles (sm120_llm_decode, sm120_crypto_int,
│                                   #   b300_attn_tcgen05, b300_coexec_polite, b300_megavm_nvlop)
├── src/sasskit/
│   ├── audit/                      # 25-rule AuditEngine (COM-001..008, S120-001..006, S103-001..011)
│   ├── backend/                    # cubit_bridge, fatbin, patcher, mercury_bridge, nvl_bridge
│   ├── certify/                    # 4-gate CertificationFunnel, correctness, bench_local, bench_zoneb
│   ├── deploy/                     # fleet_watch (Flight Recorder + store), harvest (Day-1 laws)
│   ├── forge/                      # extract (HotLoopContract), symbolic (SymbolicRegs), loop (ForgeEngineV2)
│   ├── ir/                         # Frozen SASS IR, CFG/natural loops, windows, semantic diff
│   ├── nvlop/                      # builder (ABI lowering), fixer (V1-V6 repair loop), canary (Ed25519)
│   ├── rewrite/                    # RewritePipeline + 9 deterministic silicon-law passes
│   ├── store/                      # ArtifactStore (content-addressed blobs, certs, atomic index.tsv)
│   ├── tune/                       # Stage 1 portfolio, Stage 2 M4.7 window search, TuneOrchestrator
│   └── cli.py                      # Unified 9-subcommand `sasskit` CLI
└── tests/                          # Offline, live cubit, live nvl-verify, live SM120 GPU & CLI E2E tests
```

## Running Tests

Pin live CUDA tests to an idle GPU (`CUDA_VISIBLE_DEVICES=0`):

```bash
CUDA_VISIBLE_DEVICES=0 pytest tests -v
```

See [`docs/DESIGN_V2.md`](docs/DESIGN_V2.md) for the complete architecture specification and 17-rule catalog. Legacy v0.1 is archived at tag `v0.1-legacy`.

## License

MIT
