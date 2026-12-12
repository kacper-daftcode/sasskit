# `sasskit` v2 — Design, Roadmapa i Plan Implementacji

- **Status:** PROPOSAL / RFC
- **Data:** 2026-12-12
- **Zakres:** Nowe wcielenie `sasskit` w ekosystemie `blackwell-isa` + `cubit` + `mercury` + `blackwellsmatter.com` + `NVL-os`
- **Targety sprzętowe:** NVIDIA Blackwell `SM120` (RTX 5090 / RTX PRO 6000), `SM103a` (B300 SXM6), `SM100a` (B200), `SM121a` (GB10), z gotowością Day-1 pod `SM107` (Vera Rubin NVL72)

---

## 1. Kontekst: dlaczego v0.1 utknął i jaki jest sens istnienia `sasskit`

### 1.1 Niezmienny sens istnienia (Raison d'être)

> **Transparentna, post-kompilacyjna optymalizacja binarnych kerneli GPU (`.cubin` / `.o` / `.so` / `.whl` / `.nvlop`) *po* `ptxas` — bez przepisywania modeli i źródeł CUDA/C++/Triton od zera.**

Ten cel doskonale współgra z **Zasadą 1 `NVL-os` (*Hybrid Microkernel*)**: standardowe frameworki (`vLLM`, `PyTorch`, `Triton`, `FlashInfer`, `DeepGEMM`, `CUTLASS`) działają bez modyfikacji źródeł, a ręczne/agentowe SASS wchodzi wyłącznie na gorących pętlach i taskletach `MegaVM`.

### 1.2 Dlaczego `sasskit` v0.1 (czerwiec 2026) utknął

1. **Połowa kodu v0.1 łatała ówczesne braki `cubit`a i wiedzy o ISA.**
   W v0.1 siedziały własny parser ELF (`core/cubin.py`), regexowy dekoder z fallbackiem na `cuobjdump`, łatanie bitów rejestrów (`bit_position = -1`), ręczne encodery `make_sts`/`make_bra`, kosztowne trampoliny `BRA → LDS → 2×NOP → insn → STS → BRA` (mimo że `NOP` na SM120 ma `CtrlClass::Nop` i ignoruje stall) oraz twarde zabetonowanie pod SM120.
2. **Ślepe mutacje bez wyroczni legalności i bez fizyki krzemu.**
   `reforge.py` losowo zamieniał sąsiednie instrukcje i zmieniał `stall ±1`, traktując brak crasha jako dowód poprawności. Tymczasem pomiary z `blackwellsmatter.com` dowiodły, że:
   - obniżenie stalla o 1 (np. `ISETP → @P` S13→S12 albo `MMA → non-MMA` WAW <25 cy) często nie crashuje w prostym teście, tylko powoduje cichą korupcję bitów pod wyższym occupancy;
   - SMSP na SM120 integruje klasy ALU w oknie **8–32 instrukcji** (`#005`), więc lokalny `swap(i, i+1)` nie tylko nie pomaga, ale często rozbija grupowanie barier.
3. **LLM w `forge` musiał wykonywać pracę assemblera zamiast architekta.**
   `forge/engine.py` kazał modelowi ręcznie numerować fizyczne rejestry (`R0..R61`, siatka parzysta, `Rc ≠ Rd+1`) i polegał na metrykach `ncu` — które na SM120 potrafią pokazywać `<36%` utylizacji w momencie uderzenia w fizyczną ścianę portu (`#005`). W `kangaroo-sm120` (`#003`) udowodniono, że **symboliczny/programowy SASS + `cubit`** bije zamknięty ręczny asembler o ponad 20%.

### 1.3 Co zmieniło się w ekosystemie (grudzień 2026)

- **`blackwell-isa`:** 164 815 wariantów kodowania (SM120 100.00% zmierzony, SM103a/SM100a 99.16%, SM121a 98.38%), pełne role operandów, klasy sterowania i tabele `stallfix`.
- **`cubit`:** 1 811 600 / 1 811 600 strict round-trip (SM120), 157/157 cubinów byte-exact przez `disassemble --frozen → asm -T`, fail-closed safety guards (`BUG-008/037/040/060/088/488`), symboliczny alokator rejestrów `ra --mode full --target sm120`, 25+ flag schedulera i alokatora barier (`CUBIT_SCHED2`, `CUBIT_SCHED_TIER2`, `CUBIT_SB_SM120=v5`, B300 Mode A `P0-1..P0-4e`), kontrakt replay `M4.7` (`SchedKernelPlan.orders`), `prof_cubin`, oraz formalny weryfikator `CUBIT_VERIFY` + `CUBIT_VERIFY_FLOW` + `CUBIT_DEP_VERIFY` + `cubit legality-diff`.
- **`mercury`:** lock-free W^X `LD_PRELOAD` eksponujący 949 ROT13-obfuskowanych knobów `ptxas`.
- **`blackwellsmatter.com` (Notatki #001–#015):** empiryczne prawa fizyki krzemu GB202 & B300 (podjednostki ALU Class A/B/S, 0% overlap `FFMA2×IMAD/HFMA2`, 6-read RF wall `FFMA2` i `Y=0` zabijające `.reuse`, `LDTM`/`STTM` `16x256b` cliffs vs kontekst `STSM_T`, `CREDUX`, 2.5× skompresowane L2 na GB202 i cichy bug `ptxas 13.3` bez `.ENL2`, `L2::evict_first` `0x12f00000`, `5.04×` L1/SMEM spill cliff i pułapka `setmaxnreg` CFG-merge, `175 µs` VRM ramp na SM120, asymetryczna moc Port-B / 1100 W wall na B300, determinizm bit-exact).
- **`NVL-os`:** produkcyjny system operacyjny dla 8 → 1 008 GPU z `nvl-verify` (GPU-eBPF `V1–V6`, `<1 ms`, Ed25519 `.nvlop`), `MegaVM` (`12.8 µs` RCU hot-swap, lock-free `FlightRecorderEntry`), twardą izolacją `Zone A / Zone B` (`clone3` + cgroups v2 + rozłączne Green Contexts / `TrustedSpatialMps`), zero-code bootstrapem (`sitecustomize.py` `--vmm`/`--greenctx`), telemetrią `CusumFingerprintMonitor` / `Berth` 2D QoS oraz `nvl-harvest`.

---

## 2. Miejsce w ekosystemie i granice odpowiedzialności

`sasskit` v2 zamyka wzorzec **Untrusted Optimizer + Trusted Verifier (GPU-eBPF)** — jest brakującym ogniwem między `cubit` a `nvl-verify`/`NVL-os`:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│  WIEDZA O KRZEMIE (dane empiryczne)                                        │
│  blackwell-isa (sm120/121a/103a/100a) · blackwellsmatter.com · nvl-harvest │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────┴───────────────────────────────────────┐
│  RDZEŃ KOMPILACJI & IR (deterministyczny, fail-closed, 0 searchu)          │
│  cubit (Rust + PyO3)                  mercury (949 knobów ptxas dla PTX)   │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────┴───────────────────────────────────────┐
│  >>> SASSKIT v2 <<<   (POZA TCB — audytor, optymalizator, forge, deploy)   │
│  • audit:       statyczny rentgen .cubin/.so/.nvlop pod prawa krzemu       │
│  • rewrite:     deterministyczne passy IR→IR (peepholes, L2, .reuse, RA)   │
│  • tune:        portfolio SchedConfig + M4.7 replay + Zone B AB/BA         │
│  • build-nvlop: pakowanie i naprawa taskletów pod bramki V1–V6 MegaVM      │
│  • forge:       agentowa ewolucja symbolicznego SASS z feedbackiem audit   │
│  • deploy:      patch fatbinów + libsasskit_hook.so (--sasskit w NVL-os)   │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼  każdy artefakt przechodzi bramkę
┌────────────────────────────────────┴───────────────────────────────────────┐
│  TCB & SYSTEM OPERACYJNY FLOTY                                             │
│  nvl-verify (V1–V6, <1 ms, Ed25519) → NVL-os (Zone A/B, MegaVM RCU, fleet) │
└────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 Tabela podziału odpowiedzialności

| Projekt | Rola w ekosystemie | W TCB? | Search / GPU-in-the-loop? |
|---|---|---|---|
| **`blackwell-isa`** | Empiryczna baza kodowania, ról i podłóg krzemu | Dane wejściowe | Nie |
| **`cubit`** | Deterministyczny assembler, disassembler, RA, scheduler, `stallfix`, `prof_cubin`, `legality-diff` | Biblioteka rdzeniowa | Nie (100% deterministyczny) |
| **`nvl-verify`** | Minimalny, szybki (`<1 ms`) strażnik bezpieczeństwa `V1–V6` + Ed25519 `.nvlop` | **TAK (TCB)** | Nie (`ACCEPT`/`REJECT`) |
| **`NVL-os`** | OS floty (`nvl-trayd`/`cell`/`fleet`, VMM, GreenCtx, `TrustedSpatialMps`, `MegaVM` RCU, `Zone A/B`, rollout) | **TAK (OS)** | Nie (wykonuje, izoluje, mierzy, wdraża) |
| **`sasskit` v2** | Post-kompilacyjny optymalizator, audytor i fabryka `.nvlop`/cubinów | **NIE (poza TCB)** | **TAK** (CPU portfolio + `Zone B` AB/BA + `forge`) |

### 2.2 Twarde zasady projektowe (Non-Negotiable Rules)

1. **Zero własnego parsera ELF, dekodera ISA, liveness i trampolin.** Stary rdzeń v0.1 (`core/cubin.py`, `core/decoder.py`, `analysis/*`, `recolor/patcher.py`) trafia na tag archiwalny `v0.1-legacy`. Jedynym źródłem prawdy o instrukcjach, CFG, liveness, rolach operandów, `EIATTR` i legalności jest `cubit`.
2. **Cała chirurgia na czystym IR:**
   `binarka → cubit disassemble --frozen → transformacja → cubit asm -T orig.cubin`
   (lub `cubit asm` dla taskletów `.nvlop` / standalone). Zero ręcznego patchowania bajtów w `.text` i zero trampolin `BRA→LDS→NOP→STS→BRA`.
3. **Fail-closed przed dotknięciem GPU:** żaden kandydat nie trafia na GPU bez przejścia `cubit asm` (`0 OPEX`, `0` off-grid) oraz `cubit legality-diff seed.jsonl cand.jsonl == 0` (`CUBIT_VERIFY=1 CUBIT_VERIFY_FLOW=1 CUBIT_DEP_VERIFY=1`).
4. **Dwa równoważne tryby pracy:**
   - **Standalone CLI** (działa na pojedynczym RTX 5090 / PRO 6000 / B300 bez `NVL-os`),
   - **NVL-OS Integrated** (`Zone B` jako sandbox pomiarowy, `nvl-verify` jako bramka `.nvlop`, `FlightRecorderEntry` jako źródło hotspotów, `--sasskit` w `sitecustomize.py` jako deployment).
5. **Architektura napędzana danymi:** zero zahardkodowanych opóźnień i limitów w Pythonie — wszystkie parametry krzemu pochodzą z `blackwell-isa`, `cubit/tables/{dep_latency,cost}_*.json` oraz profili `nvl-harvest` (gotowość Day-1 na `sm_107`).

---

## 3. Struktura repozytorium `sasskit` v2

```text
sasskit/
├── pyproject.toml                       # Python 3.11+, zależy od `cubit` (PyO3)
├── csrc/
│   ├── libsasskit_hook.c                # Lekki LD_PRELOAD hook na CUDA Driver API
│   └── Makefile                         # Kompilacja -> build/libsasskit_hook.so
├── rules/
│   ├── sm120_laws.toml                  # Deklaratywne parametry reguł SM120 (#003-#015)
│   ├── sm103a_laws.toml                 # Deklaratywne parametry reguł B300 (#007-#015)
│   ├── schema_harvest.toml              # Mapowanie profilu `nvl-harvest` (Day-1 sm_107)
│   └── profiles/
│       ├── sm120_llm_decode.toml        # Gotowy profil passów + flag cubit
│       ├── sm120_crypto_int.toml
│       ├── b300_attn_tcgen05.toml
│       ├── b300_coexec_polite.toml      # Profil "kulturalnego współlokatora" Zone B
│       └── b300_megavm_nvlop.toml       # Profil budowania taskletów .nvlop
├── src/sasskit/
│   ├── __init__.py
│   ├── cli.py                           # Unified CLI
│   ├── backend/
│   │   ├── cubit_bridge.py              # Jedyny adapter do PyO3 `cubit` (+ fallback CLI)
│   │   ├── fatbin.py                    # Ekstrakcja/pakowanie cubinów z .o/.so/.whl
│   │   ├── mercury_bridge.py            # Opcjonalny generator seedów przez mercury.so (PTX)
│   │   └── nvl_bridge.py                # Klient IPC do nvl-trayd, nvl-verify, FlightRecorder
│   ├── ir/
│   │   ├── model.py                     # Lekki widok nad frozen SASS + CFG + liveness z cubit
│   │   ├── windows.py                   # Wyznaczanie okien pętli (natural loops z cubit::cfg_flow)
│   │   └── diff.py                      # Semantyczny diff SASS i raportów prof_cubin
│   ├── audit/
│   │   ├── engine.py                    # Runner reguł -> AuditReport + AuditPlan
│   │   ├── rules_common.py              # Reguły wspólne (occupancy, spill cliff, stalle)
│   │   ├── rules_sm120.py               # Reguły GB202 (Class A/B/S, .ENL2, HMMA Y=1, I-cache)
│   │   ├── rules_sm103a.py              # Reguły B300 (FFMA2×IMAD, 6-read RF, TMEM, CREDUX, EX2)
│   │   └── report.py                    # Formatowanie terminal / JSON / SARIF / Markdown
│   ├── rewrite/
│   │   ├── pipeline.py                  # Kompozytor passów + auto-gate (legality-diff po każdym passie)
│   │   ├── reuse_inject.py              # Legalne .reuse + wymuszenie Y=1 (#011)
│   │   ├── b300_ffma2_ur.py             # Hoist stałych pętli do FFMA2_R_R_UR_R (+50.5%)
│   │   ├── sm120_port_balance.py        # LOP3→SGXT.U32, PRMT→HADD2.H1H1A (#005)
│   │   ├── b300_credux.py               # 5× SHFL.BFLY+FMNMX → CREDUX.MAX.F32 (#007)
│   │   ├── l2_policy.py                 # desc[UR]=0x12f00000 evict_first + fix ptxas .ENL2 (#004,#014)
│   │   ├── ws_yield_polarize.py         # Y=1 na HMMA / Y=0 na ALU w warp-spec CTA (#005)
│   │   ├── reg_rescue.py                # Beztrampolinowy RA (cubit ra + R→UR + remat)
│   │   └── coexec_polite.py             # Złożony pass pod współlokację Zone A/B (L2 EF + STG.CS)
│   ├── certify/
│   │   ├── funnel.py                    # Lejek Bramki 0 → 1 → 2 → 3 (GateResult, CandidateCert)
│   │   ├── bench_local.py               # Lokalny AB/BA harness (iso-clock + power-cap + VRM warmup)
│   │   ├── bench_zoneb.py               # Sandboxowy AB/BA harness przez nvl-trayd Zone B
│   │   └── correctness.py               # Bit-exact / ULP / memcheck / determinizm (#015)
│   ├── tune/
│   │   ├── portfolio.py                 # Etap 1: przeszukiwanie SchedConfig + RA + mercury seeds
│   │   ├── window_search.py             # Etap 2: M4.7 replay (SchedKernelPlan.orders) + CELL_ROWS
│   │   └── orchestrator.py              # Budżet czasu, deduplikacja SHA-256, checkpointy stanu
│   ├── nvlop/
│   │   ├── builder.py                   # Kompilacja .cubin/.sass → .nvlop zgodne z ABI MegaVM
│   │   ├── fixer.py                     # Pętla naprawcza błędów z nvl-verify (V2/V3/V4/V5/V6)
│   │   └── canary.py                    # Podpis Ed25519 + VerifyPackage + 1-SM Shadow Canary
│   ├── forge/
│   │   ├── extract.py                   # Auto-ekstrakcja gorącej pętli z cubit CFG + liveness
│   │   ├── symbolic.py                  # Generator / kontrakt symbolicznego SASS -> cubit ra --mode full
│   │   └── loop.py                      # Pętla agentowa z diagnostyką audit + sprzężeniem z tune
│   ├── deploy/
│   │   └── fleet_watch.py               # Odczyt FlightRecorderEntry + kolejkowanie nocne Zone B
│   └── store/
│       └── registry.py                  # Content-addressed repozytorium artefaktów (sha256 -> cert)
└── tests/
    ├── fixtures/                        # Zanonimizowane frozen SASS SM120 + B300 (100% CPU offline)
    ├── test_audit.py
    ├── test_rewrite.py
    ├── test_funnel.py
    ├── test_nvlop.py
    └── silicon/                         # Bramki krzemowe (SM120 + B300, uruchamiane ręcznie/nocą)
```

---

## 4. Kontrakty międzyrepozytoryjne

### 4.1 Zmiany w `cubit` (nieinwazyjne, 0 zmian bajtowych na domyślnych ścieżkach)

| ID | Pliki w `cubit` | Zmiana | Cel |
|---|---|---|---|
| **C1** | `src/scheduling_pass.rs`, `src/dep_stall.rs`, `src/main.rs` | Wydzielenie jawnej struktury `SchedConfig` obejmującej wszystkie ~25 flag `CUBIT_*` (`CUBIT_SB_*`, `CUBIT_SCHED2*`, `CUBIT_LOAD_*`, `CUBIT_WAIT_*`, `CUBIT_TENSOR_YIELD`, `CUBIT_YIELD_HOLD`, `CUBIT_FLAG_RULE`, `CUBIT_SCHED_TIER2`, `cell_rows`) + `SchedConfig::from_env()` | Równoległy search wielu konfiguracji w jednym procesie bez wyścigów na `env` |
| **C2** | `src/python.rs` | PyO3 in-memory API: `disassemble_frozen(cubin_bytes, kernel=None) -> dict[str, str]`, `asm_template(sass_text, template_bytes, config=None, allow_regcount_change=False) -> (bytes, dict)`, `asm_standalone(sass_text, config=None) -> (bytes, dict)` | Skrócenie ewaluacji CPU z ~80 ms (subprocess + I/O) do `< 5 ms` |
| **C3** | `src/python.rs` (nad `src/legality.rs`) | Ekspozycja `legality_report(sass_text, config=None, flow=True) -> dict` oraz `legality_diff(seed_report, cand_report) -> dict` (schemat `cubit-legality-1`) | Bramka 1 działa w całości w pamięci bez plików JSONL |
| **C4** | `src/python.rs` (nad `src/cfg_flow.rs`) | Ekspozycja `cfg_analyze(sass_text) -> dict` (`blocks`, `succ`, `pred`, `loops: [{header, backedges, body_insns, depth}]`, `indirect_targets`, `tail`) | Jedno źródło prawdy o CFG i pętlach dla `audit`, `tune` i `forge` |
| **C5** *(opcjonalnie w M3)* | `src/ra_target.rs` | Rozszerzenie `cubit ra --mode full --target sm103a` (siatka rejestrów B300, `UR64..UR254`, `LDTM`/`STTM`, pary `.F32x2`) | Pełny beztrampolinowy `reg_rescue` i symboliczny `forge` także na B300 |

### 4.2 Zmiany w `NVL-os` (cienkie punkty wpięcia, bez powiększania TCB)

| ID | Pliki w `NVL-os` | Zmiana | Cel |
|---|---|---|---|
| **N1** | `crates/nvl-verify/src/lib.rs`, `Cargo.toml` | Synchronizacja `nvl-verify` z najnowszym `cubit`: (a) aktualizacja `V3_GUARDED_ATOMIC_BUG080` do polityki `A88` (`S13` z `dep_latency_sm103a.json`), (b) podbicie tabeli `dep_latency_sm103a.json` (`633 → 882` komórki), (c) usunięcie ręcznych dekoderów pokrytych przez `sm103a.json` | Pełna zgodność praw krzemu między `sasskit` a `nvl-verify` |
| **N2** | `sdk/python/nvl_sdk/bootstrap/sitecustomize.py`, `crates/nvl-trayd/src/supervisor.rs`, `crates/nvl-ctl/src/main.rs` | Opcjonalna flaga `--sasskit=record\|apply` (`NVL_SASSKIT_MODE`, `NVL_SASSKIT_STORE`) wstrzykująca `LD_PRELOAD=libsasskit_hook.so` dla uruchamianych procesów | Zero-code obserwacja i podmiana zoptymalizowanych cubinów w `vLLM`/`PyTorch`/`Triton` |
| **N3** | `sasskit/backend/nvl_bridge.py` (klient istniejących RPC) | Wykorzystanie istniejących `job_spawn` (`Zone B`, `HardIsolatedGreenCtx`, `timeout`) oraz `TrayRequest::VerifyPackage` — zero nowych opcodów RPC na start | Natychmiastowy sandbox `Zone B` i weryfikacja `.nvlop` bez ingerencji w protokół |

---

## 5. Specyfikacja 6 modułów `sasskit` v2

### 5.1 `audit` — Statyczny Linter Praw Krzemu

**Wejście:** `.cubin`, `.o`, `.so`, `.whl`, `.nvlop` lub `.sass` + target (`auto` z `e_flags` lub jawny `sm120` / `sm103a` / `sm100a` / `sm121a` / `sm107`).
**Wyjście:** `AuditReport` (CLI / JSON / SARIF / Markdown) + `AuditPlan` (lista konkretnych okien `[start, end)` i rekomendowanych passów/flag).

#### Katalog 17 reguł MVP

| ID | Arch | Co wykrywa (statycznie z `frozen SASS` + `prof_cubin` + `cfg_analyze`) | Szacowany wpływ | Automatyczny cel |
|---|---|---|---|---|
| `COM-001` | All | **Granule Regcount Gap:** `peak_live_r + 2` (z `cubit ra --report`) mieści się w niższej granuli wielokrotności 8 niż `EIATTR_REGCOUNT` | +15%..+50% occupancy | `rewrite:reg-rescue` |
| `COM-002` | All | **L1/SMEM Unified Spill Cliff (`#014`):** gęste `LDL`/`STL` w pętli przy wysokim `.nv.shared` (>56 reg/thr @ 228 KB B300 → `5.04×`, analogicznie SM120 → `3.25×`) + sygnatura `setmaxnreg` CFG-merge | 2–5× latencja spilla | `rewrite:reg-rescue` / alert |
| `COM-003` | All | **Over-stalled ALU / Guard vs Silicon Floor:** nadmiarowe stalle w pętlach względem `dep_latency_*.json` (`have > need`) | 3–20% IPC | `tune` (`CUBIT_SCHED2_LOWER`) |
| `COM-004` | All | **Dead / Missing `.reuse` (`#011`):** (a) `.reuse` na słowach z `Y=0` (100% martwe w krzemie), (b) powtarzające się źródła bez `.reuse` | +10%..+41% RF BW | `rewrite:reuse-inject` |
| `COM-005` | All | **Suboptimal Scoreboard / Phantom RB / Barrier Starvation:** porównanie obecnego harmonogramu z `CUBIT_SB_SM120=v5` / B300 Mode A `P0-4e` (`prof_cubin`) | 5–60% na SB-starved | `tune` (Etap 1) |
| `COM-006` | All | **Silent Traps & OPEX:** `OPEX` (stall ≥12 + Y=1), `CS2R` odd-pair side-effect (`#004`), `LDCU.256` na SM120 (`Xid 13`), `ISETP.GE` w pętli `QMMA` | Poprawność / brak Xid | Raport krytyczny |
| `S120-001` | SM120 | **Port B Overload (`#005`):** udział `LOP3 + PRMT > 33%` w oknach 8–32 op w gorących pętlach; kandydaci `LOP3 → SGXT.U32` i `PRMT → HADD2.H1H1A` | do +20% ALU rate | `rewrite:sm120-port-balance` |
| `S120-002` | SM120 | **Missing `.ENL2` on `LDG.E.EF.{64,128}` (`#014`):** cichy bug `ptxas 13.3` wyrzucający linie z 2.5× skompresowanego L2 przy `COMP_GENERIC=1` | do 2.04× GEMV | `rewrite:l2-policy --fix-enl2` |
| `S120-003` | SM120 | **Streaming Weights without `L2::evict_first` (`#004`):** duże pętle `LDGSTS`/`LDG` używające `desc[UR4]` zamiast polityki `0x12f00000` | -6..8% E2E decode | `rewrite:l2-policy --evict-first` |
| `S120-004` | SM120 | **Warp-Spec `HMMA` Yield Polarization (`#005`):** `HMMA` z `Y=0` obok ko-rezydentnego ALU (26% quadrant skew) | -26% → 0.02% skew | `rewrite:ws-yield-polarize` |
| `S120-005` | SM120 | **L1 I-Cache Cliff (`#003`):** rozmiar gorącej pętli > 128 KB | -4%..+10% | Raport + wskazanie pętli |
| `S103-001` | B300 | **`FFMA2 × {IMAD, HFMA2}` `d=1` Anti-Pairing (`#007`):** pary o `0%` overlapu (w tym `IMAD.MOV.U32`) w pętlach | +3..15% softmax/rescale | `tune` (Etap 2 `orders`) |
| `S103-002` | B300 | **`FFMA2_R_R_R_R` 6-Read RF Wall (`#011`):** brak `.reuse` lub niezmiennicze źródło w GPR kwalifikujące się do `FFMA2_R_R_UR_R` | +41%..+50.5% FFMA2 | `rewrite:b300-ffma2-ur` / `reuse-inject` |
| `S103-003` | B300 | **Softmax `MUFU.EX2` Pacing (`#007`):** `hw_cy / EX2` vs gold-standard `5.46 cy/EX2` (`1× FFMA2 : 2× EX2`), back-to-back `S≥6`, flagowanie `MUFU.EX2.BF16x2` (`-9.86%`) | +5..30% softmax | `tune` (Etap 2) |
| `S103-004` | B300 | **TMEM Cliffs (`#007`, `#011`):** `LDTM`/`STTM` `16x256b` (`2.25×`/`3.24×`), split `16x32b`, `tcgen05.cp` obok MMA (`+37.2%`), brak `LDTM.MAX.STAT` — **z kontekstem `STSM_T`** (przy transpozycji `swap_ab` sugeruje widening `1x→2x/4x`, nie zamianę na `32x32b`) | +7%..+29% epilog | Raport / wskazówka źródłowa / `forge` |
| `S103-005` | B300 | **Warp Reduction Tree → `CREDUX` (`#007`):** 5-etapowy wzorzec `SHFL.BFLY + FMNMX` | do 4.04× redukcja | `rewrite:b300-credux` |
| `S103-006` | B300 | **Hopper-Legacy `K=128` Promotion obok `UTCQMMA` (`#007`):** okresowe drenowanie TMEM do FP32 CUDA cores wewnątrz K-loopa FP8 | do 1.78× | Raport architektoniczny / `forge` |

---

### 5.2 `rewrite` — Deterministyczne Passy SASS→SASS

Każdy pass realizuje protokół:

```python
class RewritePass(Protocol):
    name: str
    supported_archs: frozenset[str]
    def analyze(self, kernel: KernelIR, plan: AuditPlan | None) -> list[Site]: ...
    def apply(self, kernel: KernelIR, sites: list[Site]) -> RewriteResult: ...
```

**Niezmiennik `RewritePipeline`:** po każdym passie uruchamiana jest Bramka 0 (`cubit asm`) + Bramka 1 (`legality_diff == 0`). Naruszenie legalności lub nieaktualnych offsetów `EIATTR` powoduje **atomowy rollback** tego passa z jawną diagnostyką.

Passy:
1. **`reuse_inject`:** wstrzykuje legalne `.reuse` (z poszanowaniem `claim_forbid` z `blackwell-isa`), wymusza `Y=1` (`#011`) i potwierdza `0 REUSE FLAG`.
2. **`l2_policy`:**
   - `--fix-enl2`: przywraca `.ENL2` (lub `.CA`) na `LDG.E.EF.{64,128}` (`#014`),
   - `--evict-first`: alokuje wolną parzystą parę `URk:URk+1`, wstawia w prologu `UMOV URk, 0x12f00000; UMOV URk+1, URZ;` i przepina wskazane streamingowe `LDG`/`LDGSTS` na `desc[URk]` (`#004`).
3. **`sm120_port_balance`:** w blokach z `S120-001` zamienia ciągłe maski `LOP3.LUT` → `SGXT.U32` (Port B → Class S) oraz 16-bitowe foldy `PRMT`+`HADD2` → `HADD2.H1H1A` (Port B → Class A).
4. **`b300_ffma2_ur`:** wykrywa loop-invariant pary GPR czytane przez `FFMA2_R_R_R_R`, przerzuca przez `R2UR` w preheaderze pętli na parzystą parę `UR` i przepisuje na `FFMA2_R_R_UR_R` (`3.00 → 2.00 cy`, `+50.5%`).
5. **`b300_credux`:** zwija pełne 5-etapowe drzewo `SHFL.BFLY(16,8,4,2,1) + FMNMX` w niezdywergowanym bloku do pojedynczego `CREDUX.{MAX,MIN,MAXABS}.F32`.
6. **`ws_yield_polarize`:** ustawia `Y=1` na `HMMA` i `Y=0` na ko-rezydentnych ścieżkach ALU w warp-specialized CTA (`#005`).
7. **`reg_rescue` (zastępuje stary `recolor`, 0 trampolin):**
   - Krok A: `cubit ra --mode full --target <arch>` — bezstratna kompakcja do niższej granuli wielokrotności 8 (z `allow_regcount_change=True`).
   - Krok B (gdy brakuje 1–3 rejestrów do granuli): `R → UR` hoisting wartości uniform-invariant + rematerializacja tanich stałych `MOV R, imm`, po czym ponowne `cubit ra --mode full`. Jeśli zejście wymagałoby spilli grożących `L1/SMEM spill cliff`, pass uczciwie rezygnuje.
8. **`coexec_polite` (pod `NVL-os` Zone B / P2):** kompozycja `l2_policy(--evict-first)` + `STG.WB → STG.CS` (sub-sector RFO bypass) + `reuse_inject` + `b300_ffma2_ur` — minimalizuje presję L2/HBM i pobór mocy sąsiada `Zone B`, chroniąc `p99 ITL` ruchu `Zone A P0` (`Berth` 2D QoS / `CusumFingerprintMonitor`).

---

### 5.3 `certify` — Lejek Certyfikacji (Bramki 0–3)

```text
Kandydat SASS
   │
   ├─► [Bramka 0: Assemble & Silicon Guards]  (< 3 ms, CPU)
   │     cubit asm_template / asm_standalone
   │     • 0 OPEX, 0 BUG-008/037/040/060/088/488, 0 stale positional EIATTR
   │
   ├─► [Bramka 1: Formal Legality Oracle]     (< 10 ms, CPU)
   │     cubit legality_report (VERIFY + VERIFY_FLOW + DEP_VERIFY)
   │     • legality_diff(seed, candidate) == 0 nowych / ciaśniejszych hazardów
   │     • roundtrip_strict == 100.000%
   │     • (dla targetu .nvlop): nvl-verify V1–V6 == PASS
   │
   ├─► [Bramka 2: Cost-Model Triage & Dedup]  (< 1 ms, CPU)
   │     • SHA-256(.text) dedup (identyczne bajty mierzone max 1 raz)
   │     • cubit prof_cubin + cost_sm120.json / cost_sm103a.json
   │     • odrzuca regresje modelu bez dotykania GPU
   │
   └─► [Bramka 3: Silicon Verification & AB/BA] (GPU lokalnie LUB NVL-os Zone B)
         1. Poprawność: bit-exact (lub zadany ULP) + determinizm 3× (#015)
         2. Sanitizer: compute-sanitizer --tool memcheck (0 errors) na zwycięzcy
         3. Pomiar AB/BA (counter-ordered A-B-B-A, 15 repów, cold-L2 flush):
            • warmup > 250 µs przed pomiarem (eliminuje 175 µs VRM ramp SM120, #011)
            • tryb iso-clock (czysta mikroarchitektura)
            • tryb power-cap (realne 600 W 5090 / 1100 W B300 — łapie wygrane RF/Port-B)
            • tryb coexec-P0 (opcjonalnie: pomiar wpływu na p99 ITL sąsiada w Zone A)
         4. Akceptacja: wygrana >= 13/15 par AB/BA i mediana poprawy > próg szumu (domyślnie >1.0%)
```

---

### 5.4 `tune` — Dwuetapowy Certyfikowany Search

- **Etap 1 — Portfolio & Macro-Policy Search (< 30 s):**
  - 20–80 kombinacji `cubit::SchedConfig` (presety SM120 `v5`/dealias/load-cover/tier2/yield, B300 Mode A `P0-1..P0-4e`/flag-rule/bsync) × warianty `cubit ra` (orig / full / `--no-share`) × opcjonalne seedy `mercury.so` (dla wejść `.ptx`).
  - Po Bramce 0–2 i deduplikacji SHA-256 na GPU trafia zwykle **5–12 unikalnych kandydatów**.
  - Parametr `--sm-slice <N>` pozwala stroić dokładnie na docelowym slice'ie Green Context / `TrustedSpatialMps` (np. `24`, `32`, `116`, `148` SM).
- **Etap 2 — Windowed Micro-Search (`M4.7 replay`, < 3 min):**
  - Działa wyłącznie na 1–5 najgorętszych oknach z `AuditPlan`.
  - Korzysta wprost z `cubit::sched::SchedKernelPlan.orders` (zewnętrzna permutacja weryfikowana przez `verify_permutation` + piny) oraz bezpiecznych `CUBIT_CELL_ROWS` (tylko z udokumentowanym `floor`).
  - Beam search / SA na CPU po modelu `cost_*.json` z okresową kalibracją na GPU (30–50 ewaluacji GPU zamiast ~5 000 w CuAsmRL).

---

### 5.5 `nvlop` — Fabryka Taskletów dla `NVL-os MegaVM`

Potok `sasskit build-nvlop`:
1. Ekstrakcja funkcji `__device__` z cubina (lub wejście symboliczne z `forge`).
2. **ABI Lowering (`builder.py`):** gwarancja `RET.ABS.NODEC` / `RET.REL.NODEC` z `wait_mask=0x3F` (`V3`), brak `EXIT`/`TRAP`, whitelista `c[0x0]` (`V2`), czyste wyrównanie 16 B bez fallthrough.
3. **Iteracyjny Fixer (`fixer.py`) nad `nvl-verify --daemon` (`< 1 ms`/iteracja):**
   - `V2_REG_ENVELOPE` → `rewrite:reg-rescue --target-regs <max_regs>`,
   - `V4_OPEX_*` / `V4_SILICON_STALL_FLOOR` / `V4_UNBARRIERED_VAR_LAT` → `cubit` `stallfix` + `CUBIT_SCHED2_LAT=sm103a` + `CUBIT_SYNC_CLASSES=1`,
   - `V5_TMEM_LEAK` / `V6_TMA_SFI_*` → twardy raport fail-closed z dokładnym PC.
4. **Optymalizacja (`tune`):** Etap 1 + 2 wewnątrz koperty `max_regs`.
5. **Podpis i Canary (`canary.py`):** `nvl-verify --sign-pkg` (`Ed25519`), walidacja przez `TrayRequest::VerifyPackage` i **1-SM Shadow Canary** przed promocją do `12.8 µs` RCU hot-swapu.

---

### 5.6 `forge` v2 — Agentowy Generator Symbolicznego SASS

1. **`sasskit forge extract`:** używa `cubit.cfg_analyze` + `reg_liveness` + `pred_liveness` do automatycznej ekstrakcji kontraktu pętli (`live_in`/`live_out` dla `R`, `UR`, `P`, `UP`, barier i TMEM) oraz wygenerowania szablonu `.sass` i wyroczni poprawności.
2. **Przestrzeń generacji:** symboliczny SASS albo skrypt Python (`Regs.new(width)`) — agent nigdy nie numeruje fizycznych rejestrów i nie wpisuje ręcznych stalli/barier; deterministyczny potok `cubit ra --mode full → cubit asm` składa kod w `< 15 ms`.
3. **Feedback z `audit` zamiast ślepego `ncu`:** po każdej iteracji agent otrzymuje twarde diagnozy (`peak_live_r`, kolizje `FFMA2×IMAD`, `cy/EX2`, 6-read RF wall, bilans Port B/Class S) i wyniki AB/BA.
4. **Sprzężenie z `tune`:** każdy nowy rekord algorytmiczny jest automatycznie przekazywany do `sasskit tune` (i opcjonalnie `build-nvlop`).

---

### 5.7 `deploy` — `patch`, `libsasskit_hook.so` i integracja z `NVL-os`

1. **Static Fatbin Surgeon (`sasskit patch`):** obsługa `.cubin`, `.o`, `.so`, `.whl` (w tym skompresowanych fatbinów CUDA 12/13) z walidacją `roundtrip-strict`.
2. **Zero-Disk-Patch Runtime Hook (`csrc/libsasskit_hook.c` → `libsasskit_hook.so`):**
   - `dlsym(RTLD_NEXT, ...)` na `cuModuleLoadData`, `cuModuleLoadDataEx`, `cuLibraryLoadData`, `cuModuleLoadFatBinary` (C11, bez RWX/self-modifying code),
   - `SASSKIT_MODE=record`: hashuje `SHA-256` ładowanych cubinów, jednorazowo zrzuca nieznane do `$SASSKIT_STORE/captured/<sha256>.cubin` i zbiera lekkie metadane launchy,
   - `SASSKIT_MODE=apply`: sprawdza `$SASSKIT_STORE/index.json` (związany przez `sha256 + arch_sm + sm_slice`) i podmienia bufor cubina w pamięci w locie — bez modyfikacji wheeli i z natychmiastowym rollbackiem przez usunięcie `env`.
3. **Integracja z `NVL-os`:**
   - flaga `nvlctl job run --vmm --greenctx --sasskit=record|apply` w `sitecustomize.py` i `nvl-trayd`,
   - `sasskit fleet-watch` czytający `FlightRecorderEntry` z `MegaVM` oraz store `record`, uruchamiający nocną optymalizację w `Zone B` i przygotowujący podpisane artefakty do ring rolloutu `nvl-fleet`.

---

### 5.8 Interfejs CLI

```bash
# 1. Forensyczny audyt binarki (SM120 lub B300, 100% CPU offline)
sasskit audit libflash_mla.so --arch auto --json audit.json

# 2. Deterministyczne passy przepisujące z automatyczną bramką legality-diff
sasskit rewrite kernel.cubin -k fwd_k512 \
  --passes reuse-inject,b300-ffma2-ur,l2-policy:evict-first \
  -o kernel.opt.cubin

# 3. Certyfikowany search (Etap 1 portfolio + Etap 2 M4.7 replay + AB/BA)
sasskit tune kernel.cubin -k fwd_k512 \
  --bench-cmd "./bench_fwd {cubin}" \
  --executor zone-b --sm-slice 116 --power-mode both \
  -o kernel.tuned.cubin --cert cert.json

# 4. Kompilacja, naprawa i podpis taskletu .nvlop dla NVL-os MegaVM
sasskit build-nvlop op_gemm.cubin --symbol op_tcgen05_gemm_v1 \
  --max-regs 168 --strict-tma-sfi --sign-key dev.seed -o op_gemm.nvlop

# 5. Agentowa ewolucja symbolicznego SASS dla wyizolowanej pętli
sasskit forge extract kernel.cubin -k MulModP --loop 0 -o spec.json
sasskit forge run spec.json --target sm120 --max-iters 30

# 6. Wdrożenie: statyczne (.o/.so/.whl) lub runtime (LD_PRELOAD)
sasskit patch libapp.so --replace orig.cubin=opt.cubin -o libapp.opt.so
sasskit store register orig.cubin opt.cubin --cert cert.json --store /var/lib/sasskit
SASSKIT_MODE=apply SASSKIT_STORE=/var/lib/sasskit LD_PRELOAD=libsasskit_hook.so python serve.py
```

---

## 6. Roadmapa i Bramki Wyjścia (M0 → M5, ~10–12 tygodni)

### M0 — Fundamenty i Mostki Cross-Repo (Tygodnie 1–2)
- `cubit`: `C1` (`SchedConfig`) + `C2`–`C4` (PyO3 in-memory API).
- `NVL-os`: `N1` (synchronizacja `nvl-verify` z `cubit` A88 i 882-komórkową tabelą B300).
- `sasskit`: tag `v0.1-legacy`, czysty szkielet v2, `cubit_bridge.py`, `fatbin.py`, `ir/{model,windows}.py`.
- **Exit Gate M0:**
  - `cubit`: pełne CI PASS (`clippy -D warnings`, `test_suite.py`, `sync_table.py --check`, 0 zmian bajtowych na ścieżce domyślnej).
  - `NVL-os`: `make test` (`68/68` PASS).
  - `sasskit`: `disassemble_frozen → asm_template` w pamięci `100%` bit-exact na 20 produkcyjnych cubinach (10 SM120 + 10 B300) w `< 5 ms`/kernel.

### M1 — `sasskit audit`: Rentgen Binariów SM120 & B300 (Tydzień 3)
- Silnik reguł `audit/engine.py`, `rules/{sm120,sm103a}_laws.toml`, wszystkie 17 reguł MVP, eksport JSON/Markdown + `AuditPlan`.
- **Exit Gate M1 (Demo #1):**
  - 100% offline CI na 30+ fixture'ach; `0` false-positive na wzorcowych kernelach (`fa4_fwd_hdim64`, `kangaroo-sm120` Stage 10).
  - Na shipping binarkach **FlashMLA**, **DeepGEMM**, **CUTLASS FMHA** i **vLLM-Moet** automatyczne wykrycie: `121` kolizji `FFMA2×IMAD`, `LDTM.16x256b` z rozróżnieniem kontekstu `STSM_T`, brak `.ENL2` na `LDG.E.EF.128`, martwe `.reuse` przy `Y=0` oraz luki granuli rejestrów.

### M2 — Lejek Certyfikacji + `sasskit tune` (Etap 1 & 2) (Tygodnie 4–5)
- `certify/{funnel,correctness,bench_local}.py`, `tune/{portfolio,window_search,orchestrator}.py`, `mercury_bridge.py`.
- **Exit Gate M2 (Demo #2):**
  - Na żywym krzemie **SM120** i **B300 (`100.96.121.88`)**: automatyczne, powtarzalne przyspieszenie **min. 3 produkcyjnych kerneli** bez edycji źródeł, `>= 13/15` AB/BA, `0 OPEX`, `0` bit-diffów (lub zadany ULP), `0` błędów `memcheck`.
  - Czas strojenia jednego kernela: `< 3 min` (Etap 1 `< 30 s`).

### M3 — `sasskit rewrite`: Deterministyczne Passy Praw Krzemu (Tygodnie 6–7)
- `rewrite/pipeline.py` (atomowy rollback po Bramce 0+1) + 6 passów pierwszej fali (`reuse_inject`, `l2_policy`, `b300_ffma2_ur`, `sm120_port_balance`, `b300_credux`, `ws_yield_polarize`) + `reg_rescue` (bez trampolin) + `coexec_polite`.
- **Exit Gate M3 (Demo #3):**
  - Każdy pass ma testy offline (`legality_diff == 0`, `roundtrip_strict`) oraz po 1 dowodzie krzemowym (`0` memcheck err): `l2_policy` (`evict_first` + `.ENL2`), `b300_ffma2_ur` i `b300_credux` (`15/15` AB/BA), `reg_rescue` (spadek o pełną granulę na realnym kernelu z `0` trampolin i `0` spilli).

### M4 — Integracja z `NVL-os`: Fabryka `.nvlop`, Sandbox `Zone B` i `libsasskit_hook.so` (Tygodnie 8–10)
- `nvlop/{builder,fixer,canary}.py`, `certify/bench_zoneb.py`, `csrc/libsasskit_hook.c`, `store/registry.py`, `sasskit patch`, integracja `N2` (`--sasskit` w `sitecustomize.py` i `nvlctl`).
- **Exit Gate M4 (Demo #4):**
  - Na `1× B300`: `build-nvlop` buduje, naprawia, optymalizuje, podpisuje `op_tcgen05_gemm_v1.nvlop`, przechodzi `VerifyPackage` i wykonuje żywy `12.8 µs` RCU hot-swap w `MegaVM`.
  - Celowy `Xid 31` kandydata w `bench_zoneb.py` izolowany w `Zone B` (`< 500 ms` recovery, `0` błędów `Zone A P0`).
  - `nvlctl job run --vmm --greenctx --sasskit=apply` w locie podmienia cubin w niemodyfikowanym procesie PyTorch/vLLM (`0` bit-diffów).
  - Profil `coexec_polite` mierzalnie obniża spowolnienie `Zone A p99 ITL` przy równoległym `Zone B`.

### M5 — `sasskit forge` v2, Pętla Flotowa i Gotowość Day-1 `Vera Rubin (sm_107)` (Tygodnie 11–12)
- `forge/{extract,symbolic,loop}.py`, `deploy/fleet_watch.py` (odczyt `FlightRecorderEntry`), schemat konsumpcji profilu `nvl-harvest` pod Day-1 `sm_107`.
- **Exit Gate M5:**
  - `forge` v2 generuje symboliczny SASS zalokowany przez `cubit ra --mode full`, bijąc baseline `nvcc` na wyizolowanej pętli bez ręcznej numeracji rejestrów.
  - Przelot E2E nocnego okna (najpierw `1× B300`, następnie kontrolowany nocny slot `hgx-02`): `record → audit → rewrite+tune → certify → apply`, `0` wycieków VMM, `0` regresji `Zone A`.

---

## 7. Kolejka zadań implementacyjnych (`T01`–`T20`)

| Task | Repo | Pliki | Zakres | Kryterium ukończenia |
|---|---|---|---|---|
| **T01** | `cubit` | `src/scheduling_pass.rs`, `src/dep_stall.rs`, `src/main.rs` | Wydzielenie `SchedConfig` + `SchedConfig::from_env()` | 100% testów `cubit` PASS, 0 zmian bajtowych |
| **T02** | `cubit` | `src/python.rs` | PyO3: `disassemble_frozen`, `asm_template`, `asm_standalone`, `legality_report`, `legality_diff`, `cfg_analyze` | Testy pytest na SM120 + B300 cubinach |
| **T03** | `NVL-os` | `crates/nvl-verify/src/lib.rs`, `Cargo.toml` | Synchronizacja `nvl-verify` z `cubit` A88 (`BUG-080`) i `dep_latency_sm103a.json` (882) | `make test` (`68/68` + nowe testy S13 vs S12) |
| **T04** | `sasskit` | `pyproject.toml`, `backend/{cubit_bridge,fatbin}.py`, `ir/{model,windows}.py` | Tag `v0.1-legacy`, czysty szkielet v2, ekstrakcja `.o`/`.so`/`.whl`, model IR nad `cubit` | Roundtrip 20 cubinów `< 5 ms`/kernel w pamięci |
| **T05** | `sasskit` | `rules/{sm120,sm103a}_laws.toml`, `audit/{engine,rules_common,report}.py` | Silnik reguł + `COM-001..006` + CLI `sasskit audit` | Unit testy offline + JSON + `AuditPlan` |
| **T06** | `sasskit` | `audit/{rules_sm120,rules_sm103a}.py` | Reguły `S120-001..005` i `S103-001..006` (kontekst `STSM_T`, okno 8–32 op) | Odtworzenie audytów FlashMLA, DeepGEMM, CUTLASS FMHA, vLLM-Moet |
| **T07** | `sasskit` | `certify/{funnel,correctness,bench_local}.py` | Bramki 0–3, AB/BA 15 repów, cold-L2, warmup >250 µs, iso-clock + power-cap, `memcheck` | Testy offline Bramki 0–2 + test stabilności na SM120 i B300 |
| **T08** | `sasskit` | `tune/{portfolio,orchestrator}.py`, `backend/mercury_bridge.py` | Etap 1: portfolio `SchedConfig` + `ra` + dedup SHA-256 + ranking `cost_*.json` + seedy `mercury` | Pierwsze automatyczne pobicie `ptxas` bez edycji źródeł (SM120 + B300) |
| **T09** | `sasskit` | `tune/window_search.py` | Etap 2: beam search / SA nad `SchedKernelPlan.orders` (`M4.7 replay`) + `CUBIT_CELL_ROWS` | Mierzalna poprawa nad Etapem 1 na pętli z `FFMA2×IMAD` lub `MulModP` |
| **T10** | `sasskit` | `rewrite/{pipeline,reuse_inject,ws_yield_polarize}.py` | Pipeline z atomowym rollbackiem + `reuse_inject` (`Y=1`) + `ws_yield_polarize` | `0 REUSE FLAG`, `legality_diff == 0`, test krzemowy SM120 + B300 |
| **T11** | `sasskit` | `rewrite/l2_policy.py` | `--fix-enl2` oraz `--evict-first` (`desc[UR] = 0x12f00000`) z bezpieczną alokacją pary `UR` | Test krzemowy SM120 (`COMP_GENERIC=1` + redukcja eksmisji KV) |
| **T12** | `sasskit` | `rewrite/{b300_ffma2_ur,b300_credux,sm120_port_balance}.py` | 3 celowane peepholes praw krzemu | `15/15` AB/BA, `0` błędów `memcheck` |
| **T13** | `sasskit` (+ `cubit` C5) | `rewrite/{reg_rescue,coexec_polite}.py` (+ `cubit/src/ra_target.rs`) | Beztrampolinowy `reg_rescue` (`ra` + `R→UR` + remat) i profil `coexec_polite`; opcjonalnie `ra --target sm103a` | Spadek o pełną granulę (0 trampolin) + test `coexec_polite` |
| **T14** | `sasskit` | `nvlop/{builder,fixer,canary}.py`, `backend/nvl_bridge.py` | Kompilator + fixer `V1–V6` + podpis Ed25519 + 1-SM Shadow Canary | Żywy `12.8 µs` RCU hot-swap taskletu w `MegaVM` na B300 |
| **T15** | `sasskit` | `certify/bench_zoneb.py` | Egzekutor `Zone B` przez `nvl-trayd` + tryb `coexec-P0` | Test `Xid 31` w `Zone B` podczas `tune` = `0` błędów `Zone A` |
| **T16** | `sasskit` | `csrc/libsasskit_hook.c`, `store/registry.py`, `cli.py` | `libsasskit_hook.so` (`record`/`apply`) + `sasskit patch` + content-addressed store | Zero-code przechwycenie i podmiana cubina w locie w PyTorch / vLLM |
| **T17** | `NVL-os` | `sitecustomize.py`, `supervisor.rs`, `nvl-ctl/src/main.rs` | Flaga `--sasskit=record\|apply` w `nvlctl` i bootstrapie | E2E `nvlctl job run --vmm --greenctx --sasskit=apply` na `1× B300` |
| **T18** | `sasskit` | `forge/{extract,symbolic,loop}.py` | `forge` v2: auto-ekstrakcja + symboliczny SASS → `cubit ra --mode full` + feedback z `audit` | Pokonanie baseline `nvcc` na wyizolowanej pętli bez ręcznej numeracji rejestrów |
| **T19** | `sasskit` | `deploy/fleet_watch.py` | Odczyt `FlightRecorderEntry` + captured store → kolejkowanie nocne w `Zone B` | Symulacja offline + przelot na `1× B300` |
| **T20** | `sasskit` + `NVL-os` | `rules/schema_harvest.toml`, `docs/` | Konsumpcja profilu `nvl-harvest` pod Day-1 `sm_107` + pełny nocny przelot E2E `hgx-02` | Nocna bramka `8× B300`: `0` wycieków VMM, `0` regresji `Zone A` |

---

## 8. Ryzyka techniczne i mitygacje

| Ryzyko | Skutek bez mitygacji | Mitygacja w architekturze |
|---|---|---|
| **Rozjazd `EIATTR` / offsetów po wstawieniu instrukcji** (np. `UMOV` w prologu lub `R2UR`) | Cichy crash przez nieaktualne tabele offsetów (`EXIT`, `MBARRIER`, `COOP_GROUP`, `BRX` — `cubit` `KNOWN_ISSUES A5`) | `cubit asm -T` domyślnie fail-closed (`allow_stale_metadata = false`); passy zmieniające długość kodu aktualizują rekordy przez `cubit::eiattr`, a przy obecności tabel `BRX` rezygnują fail-closed |
| **Cicha korupcja bitów przy agresywnych stallach** | Przechodzi smoke-test, psuje logity/trening na produkcji (`#015`) | Bramka 1 (`legality_diff == 0` z `CUBIT_VERIFY_FLOW=1`, zakaz zejścia poniżej `floor`) + Bramka 3 (bit-exact na losowych + brzegowych danych w 3 repach + `memcheck`) |
| **Szum zegarowy i termiczny w AB/BA** | Akceptacja szumu zamiast zysku (szczególnie `175 µs` VRM ramp na SM120, `#011`) | Counter-ordered `A-B-B-A` (15 repów), cold-L2 flush, warmup `> 250 µs`, oddzielnie `iso-clock` i `power-cap`, wymóg `>= 13/15` wygranych |
| **Rozjazd fizyki między `cubit`, `sasskit` i `nvl-verify`** | Wygenerowany tasklet odrzucony przez `nvl-verify` | `T03` synchronizuje `nvl-verify` z `cubit`; `sasskit` nie dubluje tabel ISA/dep — czyta z `cubit` i wywołuje `nvl-verify --daemon` jako wyrocznię |
| **Nadużycie `libsasskit_hook.so` na produkcji `hgx-02`** | Niechciana podmiana kernela w dzień | Tryb `apply` ściśle opt-in (domyślnie OFF), twarde wiązanie po `SHA-256(orig_cubin) + arch_sm + sm_slice`, wdrożenia na `hgx-02` wyłącznie w oknie nocnym po przejściu bramek na `1× B300` |
