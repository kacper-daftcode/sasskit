"""Physical SASS Feature Extractor covering all 5 feature families (C, T, D, W, H).

Pure Python 3.11+ stdlib, built natively on ``sasskit.ir.model.KernelIR`` / ``parse_frozen_sass``
and ``sasskit.audit.rules_common`` (zero duplicate SASS parsers or RD8/RD9 verifiers).

Grounded directly in silicon-verified Blackwell SM120 & B300 laws (BWM #005, #013, #020, #024,
#027, #028, #029, #030, #032):
- Set C: Cycles, SM120 Class A / Port B / Class S / TC / LSU / UDP / XU pipes,
         128-bit aligned URF quad read port (`|{UR >> 2}|`, cr19 21/21 UDP model),
         2-bank scalar RF (`R % 2`) + 1-insn opposite-bank lookahead + IMAD.WIDE parity wall,
         RD8 credit-return MIO/LDCU/SFU queues, RD9 B300 STS.128 7/8 & LDTM.16x256b.
- Set T: Consecutive operand repeats by port, HMMA B/A boundary repeats, `.reuse` + RFC flush
         counts (`hi[45]=0`), bank transition runs, pipe-switching entropy, stall histogram,
         and RD8 V3 calibrated SM120 / B300 dynamic energy estimates (pJ/warp-op, width mults).
- Set D: Offline operand/data switching statistics (XOR bit-toggle density, Hamming weight,
         zero fraction, exponent toggle rate, address repetition) + structural interactions.
- Set W: Warp role mix, shadow-compute power-theft proxy, yield-flag polarization, occupancy.
- Set H: Execution history, hardware state (fast/slow governor EMA, temp, power cap, suffix).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from sasskit.audit.rules_common import (
    analyze_rfc_zero_write_snoop,
    count_rd8_p0_soundness_violations,
)
from sasskit.ir.model import (
    ControlWord,
    KernelIR,
    SassInsn,
    parse_frozen_sass,
)

# SM120 / B300 physical execution units (BWM #005 + cubit tables/cost_sm120.json)
PIPE_CLASS_A = frozenset({
    "IMAD", "IDP", "HFMA2", "HADD2", "HMUL2", "FFMA", "FHFMA", "FHADD", "FADD", "FMUL", "F2FP",
    "I2FP", "F2IP", "FMNMX", "FMNMX3", "FSEL", "FSETP", "HSET2", "HSETP2",
    "FRND", "IADD3", "IADD", "LEA", "SEL", "MOV", "ISETP", "IMNMX", "IABS",
    "VIADD", "VIMNMX", "VIADDMNMX", "VIMNMX3", "PLOP3", "VOTE",
    "VOTEU", "R2UR", "CS2R", "DFMA", "DADD", "DMUL", "DSETP", "FFMA2", "FADD2", "FMUL2",
})
PIPE_CLASS_S = frozenset({"SHF", "SGXT", "BMSK"})
PIPE_PORT_B = frozenset({"LOP3", "PRMT"})
TCGEN05_OPS = frozenset({
    "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCIMMA", "UTCDMMA",
})
PIPE_TC = frozenset({
    "HMMA", "QMMA", "OMMA", "IMMA", "DMMA",
    "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCMMA", "UTCIMMA", "UTCDMMA",
    "UTCHMMA.SP", "UTCQMMA.SP", "UTCOMMA.SP",
})
PIPE_LSU = frozenset({
    "LDG", "LD", "LDS", "LDSM", "LDL", "LDC", "STG", "ST", "STS", "STSM",
    "STL", "STAS", "UMEMSETS", "LDGSTS", "ATOM", "ATOMG", "ATOMS", "RED", "REDG",
    "UBLKCP", "UBLKPF", "UBLKRED", "UTMALDG", "UTMASTG", "UTMAPF", "UTCCP", "UTCSHIFT", "LDTM", "STTM",
    "TLD", "TLD4", "TEX", "SULD", "SUST", "TXQ",
})
PIPE_UDP = frozenset({
    "UIADD3", "UIMAD", "ULEA", "ULOP3", "UMOV", "USHF", "USEL", "UISETP",
    "UPLOP3", "UVIMNMX", "UIMNMX", "UPRMT", "UFLO", "UPOPC", "UBREV",
    "UFFMA", "UFADD", "UFMUL", "UFHADD", "UFHFMA", "UF2FP", "UFSETP", "UFSEL",
    "UFSET", "UFMNMX", "UFRND", "UF2I", "UF2IP", "UI2F", "UI2FP", "UVIADD",
    "S2UR", "CS2UR", "LDCU",
})
PIPE_XU = frozenset({
    "MUFU", "SHFL", "REDUX", "CREDUX", "I2F", "F2I", "F2F", "FLO", "POPC", "BREV", "MATCH", "S2R",
})
PIPE_CTRL = frozenset({
    "BRA", "BRX", "BRXU", "JMP", "CALL", "RET", "EXIT", "NOP", "BAR", "BSSY",
    "BSYNC", "WARPSYNC", "DEPBAR", "MEMBAR", "FENCE", "NANOSLEEP", "SYNCS",
    "UCGABAR_ARV", "UCGABAR_WAIT", "UTCBAR", "UVIRTCOUNT", "USETMAXREG", "SETMAXREG",
    "PREEXIT", "ACQBULK", "GRIDDEPCONTROL",
})

# Calibrated 4nm Blackwell iso-clock dynamic energy per warp-instruction (pJ/warp-op)
# Standardized at realistic delta_XOR = 0.50 (BWM #027/#028 + RD10-RD13 Red-Team certified).
SM120_PJ_DYN_WARP: dict[str, float] = {
    "FFMA": 348.0,
    "FHFMA": 268.0,
    "FHADD": 225.0,
    "FADD": 327.0,
    "FMUL": 350.0,
    "HFMA2": 395.0,
    "HADD2": 315.0,
    "HMUL2": 390.0,
    "IMAD": 384.0,
    "IADD3": 331.0,
    "LEA": 328.0,
    "LOP3": 299.0,
    "PRMT": 311.0,
    "SHF": 304.0,
    "SGXT": 304.0,
    "MOV": 138.0,
    "ISETP": 192.0,
    "F2FP": 355.0,
    "IDP": 385.0,
    "MUFU": 392.0,
    "SHFL": 868.0,
    "REDUX": 738.6,        # RD10 Y-SM120-3a (7.13x vs SHFL5, 45.2c, 1/8, Q_hw=4)
    "MATCH": 792.0,        # RD10 Y-SM120-3b (U=1; scales 15-21x to 23.7 nJ_tot @ U=32)
    "CS2UR_32": 31.4,      # RD13 JJ-15 (SM120-only 0x8cb, 3.784/SM, 3.07x pJ_dyn win vs CS2R.32!)
    "CS2UR_64": 33.6,      # RD13 JJ-15 (SM120-only 0x8cb, 3.784/SM, 3.09x pJ_dyn win vs CS2R.64!)
    "CS2UR": 31.4,
    "CS2R_32": 96.2,       # RD13 JJ-15 (3.784/SM coupled INT32 ALU pipe, 4c)
    "CS2R_64": 103.8,      # RD13 JJ-14/15 (3.784/SM, symmetric lo=6/hi=6!)
    "CS2R": 103.8,
    "S2UR": 77.2,          # RD13 JJ-16/17 (0.500/SM Uniform Sysreg, 35c = +10c, 1.46x lower pJ vs S2R_UNI)
    "S2R_UNI": 112.5,      # RD13 JJ-16 (0.500/SM Uniform Sysreg, 25c)
    "S2R_LANEID": 297.4,   # RD13 JJ-16 (0.500/SM MIO/LSU w/ LDS, 27c, 2.64x uniform S2R)
    "S2R_TIDX": 336.3,     # RD13 JJ-16 (0.500/SM MIO/LSU w/ LDS, 27c, 2.99x uniform S2R)
    "S2R": 297.4,
    "BAR_SYNC": 141.3,     # RD13 JJ-4 (4.52 nJ_dyn / 32 warps @ W=32; 5.0-11.6x lower pJ_dyn vs mbarrier)
    "BAR_RED_POPC": 521.9, # RD13 JJ-5 (16.7 nJ_dyn / 32 warps @ W=32; 4.86-5.33x lower pJ_dyn vs VOTE+ATOMS/STS)
    "MBAR": 1637.5,        # RD13 JJ-4 (52.4 nJ_dyn / 32 warps @ W=32)
    "HMMA": 4285.0,
    "QMMA": 3600.0,
    "OMMA": 3000.0,
    "IMMA": 393.0,         # RD11 CC-SM120-4a (IMMA.S8: 16.125c, 885 TOPS, 0.384 pJ/op, 3.09x B/A)
    "DMMA": 1175.0,        # RD11 CC-SM120-4b (584c, -75.2% pJ_dyn vs DFMA: 11.75 vs 47.36 pJ/F)
    "LDS": 2086.0,
    "STS": 2683.0,
    "LDSM": 2090.0,
    "STSM": 2683.0,
    "LDL": 2200.0,         # RD10 Y-SM120-4a (4,263 pJ_tot, 128 B/cy L1D hit)
    "STL": 24500.0,        # RD10 Y-SM120-4a (47,540 pJ_tot = 11.15x LDL, 4.11 TB/s L2 write-through wall)
    "UMEMSETS": 174.7,     # RD10 X-SM120-2C (2.729 pJ_dyn/B @ 64 B/cy)
    "ATOMS_POPC": 18.59,   # RD12 EE-SM120-1A (ATOMS.POPC.INC.32 RZ: 2.000c)
    "ATOMS": 169.6,        # RD12 EE-SM120-1A (RZ cliff 9.12x; live Rd = 317.4 pJ = 17.07x)
    "ATOMS_CAST_SPIN": 3058.0,  # RD12 EE-SM120-2A (F32/U64 spin storm vs 325 pJ SHFL)
    "LDG_L2": 26567.0,
    "STG_L2": 30012.0,
    "LDG_DRAM": 89392.0,
    "STG_DRAM": 93844.0,
    "LDG": 26567.0,
    "STG": 30012.0,
    "LDGSTS": 25050.0,
    "LDC": 302.0,
    "LDCU": 75.0,
    "UDP": 71.0,
    "UFFMA": 36.8,         # RD10 Y-SM120-2c (1Q aligned: 7.99x pJ_dyn, 1.86x pJ_tot, +30.3% TDP!)
    "UFADD": 38.3,         # RD10 Y-SM120-2c (1Q aligned: 6.58x pJ_dyn, 1.72x pJ_tot)
    "UFMUL": 40.6,         # RD10 Y-SM120-2c (1Q aligned: 7.52x pJ_dyn, 1.89x pJ_tot)
    "UF2FP": 38.0,         # RD10 Y-SM120-1c (live F16/BF16/FP8, 4c RAW, T=max(1,#q))
    "BRA": 23.6,           # RD11 BB-SM120-2.3 (warm-L0 taken BRA vs P_nop(S01); NT=14.3)
    "BSSY": 156.2,         # RD11 BB-SM120-2.3 (17c bare; DIV50=385.0 pJ)
    # RD14 LL-S9 & MM-SM120 (provenance: explorer_only_sm120 — single-card, un-red-teamed)
    "IADD": 325.2,         # RD14 LL-S9 (explorer_only_sm120)
    "IADD_64": 561.2,      # RD14 LL-S9 (explorer_only_sm120: Port B + Class A)
    "IADD3_RD14": 385.9,   # RD14 LL-S9 (explorer_only_sm120 iso-clock atlas)
    "POPC": 111.2,         # RD14 LL-S9 (explorer_only_sm120: 18c 0.125/cy SFU)
    "FLO": 85.9,           # RD14 LL-S9 (explorer_only_sm120: 18c 0.125/cy SFU)
    "BREV": 178.9,         # RD14 LL-S9 (explorer_only_sm120: 18c 0.125/cy SFU)
    "UPOPC": 31.8,         # RD14 LL-S9 (explorer_only_sm120: 1.0/cy UDP)
    "UFLO": 31.2,          # RD14 LL-S9 (explorer_only_sm120: 1.0/cy UDP)
    "UBREV": 36.1,         # RD14 LL-S9 (explorer_only_sm120: 1.0/cy UDP)
    "UIADD3_64": 37.7,     # RD14 LL-S9 (explorer_only_sm120: UDP)
    "UIMAD_WIDE": 44.9,    # RD14 LL-S9 (explorer_only_sm120: UDP)
    "DFMA": 2890.0,        # RD14 MM-SM120 Explorer GPU 7 (explorer_only_sm120; GPU 6 clean-room verified pJ_tot=8584.3 only!)
    "NOP": 15.0,
    "NANOSLEEP": 0.0,
}

B300_PJ_DYN_WARP: dict[str, float] = {
    "FFMA": 319.0,
    "FFMA2": 490.0,        # RD11 CC-B300-3a (UR: 2.001c -22.9% pJ_dyn; 0%-.reuse: 3.002c +54.5% pJ_dyn)
    "FHFMA": 280.0,
    "FHADD": 185.0,
    "FADD": 306.0,
    "FMUL": 314.0,
    "HFMA2": 325.0,
    "HADD2": 280.0,
    "HMUL2": 320.0,
    "IMAD": 362.0,
    "IADD3": 315.0,
    "LEA": 356.0,
    "LOP3": 323.0,
    "PRMT": 329.0,
    "SHF": 319.0,
    "SGXT": 319.0,
    "MOV": 126.0,
    "ISETP": 199.0,
    "F2FP": 349.42,        # RD10 Y-B300-1c (pure bank-free VEC F2FP.F16.F32.PACK_AB)
    "IDP": 350.0,
    "MUFU": 366.0,
    "SHFL": 780.0,
    "CREDUX": 670.7,       # RD10 Y-B300-3a (8c UR / 10c R, 0.491 wops/cy, 0 Q_hw=4 knee, 8.13x vs SHFL5)
    "REDUX": 671.8,        # RD10 Y-B300-3a (44.2c, 1/8, Q_hw=4, 8.39x vs SHFL5)
    "MATCH": 750.0,        # RD10 Y-B300-3b (U=1; scales 22.7x to 58.9 nJ_tot @ U=32)
    "CS2R_32": 90.0,       # RD13 II-13 (2.000/SM coupled INT32 ALU pipe, 4c; CS2UR ABSENT on B300!)
    "CS2R_64": 96.0,       # RD13 II-13 (2.000/SM ZERO 2-reg writeback tax, symmetric lo=6/hi=6!)
    "CS2R": 96.0,
    "S2UR": 72.0,          # RD13 II-12 (0.500/SM Uniform Sysreg, 34c UIADD3 / 35c IADD3_R)
    "S2R_UNI": 105.0,      # RD13 II-12 (0.500/SM Uniform Sysreg, 25c; PoolSz 28c)
    "S2R_LANE": 280.0,     # RD13 II-12 (0.500/SM MIO/LSU w/ LDS, 32c = +7c SLOWER than uni!)
    "S2R": 280.0,
    "BAR_SYNC": 221.5,     # RD13 II-9 (7,088 pJ_tot vs 28,312 pJ_tot mbarrier = 3.99x win!)
    "BAR_RED_POPC": 540.0, # RD13 II-9 (-23.4% pJ_tot vs mbarrier, -13.4% / -107.6 W vs VOTE+STS)
    "MBAR": 884.8,         # RD13 II-9 (3.99x higher pJ_tot than hardware BAR.SYNC)
    "HMMA": 3800.0,
    "QMMA": 3200.0,
    "OMMA": 2700.0,
    "IMMA": 342.0,         # RD11 CC-B300-3d (4x-throttled IMMA.S8: 65c, 151.4 TOPS < DP4A, A/B NULL)
    "DMMA": 620.0,         # RD11 CC-B300-3c (584c, -87.6% pJ_dyn / -42.3 W vs DFMA)
    "UTCHMMA_BF16": 703500.0,
    "UTCHMMA_FP8": 701500.0,
    "UTCOMMA_NVFP4": 249340.0,
    "UTCOMMA_MX96": 319590.0,
    "LDS": 2138.0,
    "STS": 2604.0,
    "LDSM": 2127.0,
    "STSM": 2604.0,
    "LDL": 3034.0,         # RD10 Y-B300-4a (6,761 pJ_tot, LDL.32=128 B/cy/SM = 2x SM120!)
    "STL": 27659.0,        # RD10 Y-B300-4b (47,294 pJ_tot = 9.12x pJ_dyn vs LDL, 8.71 TB/s L2 wall)
    "UMEMSETS": 111.7,     # RD10 X-B300-X7B (1.746 pJ_dyn/B @ 64 B/cy, 16-op async FIFO)
    "ATOMS_POPC": 7.87,    # RD12 EE-B300-2.2 (ATOMS.POPC.INC.32 RZ: 1.0007c, 9.61 Tops/s)
    "ATOMS": 93.25,        # RD12 EE-B300-2.2 (RZ cliff 11.86x; live Rd = 260.94 pJ = 33.18x)
    "ATOMS_CAST_SPIN": 1680.0,  # RD12 EE-B300-2.5 (F32/U64 spin storm vs 99.4 pJ SHFL = 16.90x)
    "LDG_L2": 16560.0,
    "STG_L2": 29827.0,
    "LDG_DRAM": 60008.0,
    "STG_DRAM": 57317.0,
    "LDG": 16560.0,
    "STG": 29827.0,
    "LDGSTS": 14280.0,
    "LDC": 261.0,
    "LDCU": 75.5,
    "UDP": 43.1,
    "UF2FP": 30.82,        # RD10 Y-B300-1c (0x2ba/0x8ba FP16-only: 11.34x pJ_dyn, 1.571x pJ_tot, 0.961x tput, 4c)
    "BRA": 23.1,           # RD11 BB-B300-9 (legal BRA [Y:S05]: 22.2-24.0 pJ; [S01] wrong-path = 57.9 pJ!)
    "BSSY": 169.3,         # RD11 BB-B300-9 (19c bare, 2.00 c/SM cap; DIV50=368.7 pJ)
    # RD14 LL-13/LL-14/LL-17 & MM-8 (provenance: blind_certified_b300, iso-clock 2032 MHz)
    "IADD3_RD14": 375.4,   # RD14 LL-17 (blind_certified_b300: IADD3 == IADD3.X clean null p=0.092)
    "IADD3_X": 384.7,      # RD14 LL-17 (blind_certified_b300)
    "PRMT_IMM": 298.2,     # RD14 LL-14 (blind_certified_b300, bank-clean EEO)
    "PRMT_DYN": 387.9,     # RD14 LL-14 (blind_certified_b300: +87.65 pJ_dyn EEO vs PRMT_IMM)
    "BMSK": 217.9,         # RD14 LL-14 (blind_certified_b300)
    "BMSK_W": 275.3,       # RD14 LL-14 (blind_certified_b300: +58.85 pJ_dyn vs BMSK)
    "IDP_4A_U8": 394.3,    # RD14 LL-17 (blind_certified_b300: 394.27; U8==S8 null p=0.063)
    "IDP_4A_S8": 396.6,    # RD14 LL-17 (blind_certified_b300: 396.64)
    "IMAD_WIDE_RZ": 527.5, # RD14 LL-14 (blind_certified_b300)
    "IMAD_WIDE_RC": 690.8, # RD14 LL-11/14 (blind_certified_b300: +179.89 vs RZ; -38.85% vs ptxas split)
    "IMAD_HI_RZ": 491.5,   # RD14 LL-14 (blind_certified_b300)
    "IMAD_HI_RC": 670.6,   # RD14 LL-14 (blind_certified_b300: +173.10 vs RZ)
    "POPC": 142.6,         # RD14 LL-13 (blind_certified_b300: 18c 0.125/cy SFU)
    "FLO": 104.2,          # RD14 LL-13 (blind_certified_b300: 18c 0.125/cy SFU)
    "BREV": 216.2,         # RD14 LL-13 (blind_certified_b300: 18c 0.125/cy SFU)
    "UPOPC": 2.53,         # RD14 LL-13 (blind_certified_b300: 4.25c 0.481/cy UDP = 56.4x lower pJ_dyn!)
    "UFLO": 3.13,          # RD14 LL-13 (blind_certified_b300: 4.25c 0.481/cy UDP = 33.3x lower!)
    "UBREV": 9.33,         # RD14 LL-13 (blind_certified_b300: 4.25c 0.481/cy UDP = 23.2x lower!)
    "UIMAD_WIDE": 14.57,   # RD14 LL-13 (blind_certified_b300: 47.3x lower vs IMAD.WIDE 689.7!)
    "DFMA": 2103.8,        # RD14 MM-8 (blind_certified_b300: DFMA/FFMA = 5.57x = 2103.81 / 377.85)
    "FFMA_NORM50_RD14": 377.9,       # RD14 MM-8 (blind_certified_b300 norm50 reference for 5.57x DFMA ratio)
    "HFMA2_FP16_NORM50_RD14": 467.1, # RD14 MM-8 (blind_certified_b300 norm50: 467.06 pJ_dyn)
    "HFMA2_BF16_NORM50_RD14": 444.8, # RD14 MM-8 (blind_certified_b300 norm50: 444.81 = -4.76% vs FP16x2!)
    "NOP": 12.0,
    "NANOSLEEP": 0.0,
}

# Exact empirical memory width multipliers relative to .128 (BWM #028 / RD8 Front S C9)
WIDTH_MULT: dict[tuple[str, str], dict[int, float]] = {
    ("sm120", "LDS"):      {32: 0.340, 64: 0.520, 128: 1.000},
    ("sm120", "STS"):      {32: 0.386, 64: 0.524, 128: 1.000},
    ("sm120", "LDSM"):     {32: 0.330, 64: 0.522, 128: 1.000},
    ("sm120", "LDG_L2"):   {32: 0.280, 64: 0.515, 128: 1.000, 256: 1.920},
    ("sm120", "STG_L2"):   {32: 0.322, 64: 0.522, 128: 1.000, 256: 1.985},
    ("sm120", "LDG_DRAM"): {32: 0.284, 64: 0.538, 128: 1.000, 256: 1.959},
    ("sm120", "STG_DRAM"): {32: 0.257, 64: 0.504, 128: 1.000, 256: 1.917},
    ("b300",  "LDS"):      {32: 0.231, 64: 0.533, 128: 1.000},
    ("b300",  "STS"):      {32: 0.294, 64: 0.468, 128: 1.000},
    ("b300",  "LDSM"):     {32: 0.225, 64: 0.521, 128: 1.000},
    ("b300",  "LDG_L2"):   {32: 0.310, 64: 0.545, 128: 1.000, 256: 1.883},
    ("b300",  "STG_L2"):   {32: 0.252, 64: 0.510, 128: 1.000, 256: 1.977},
    ("b300",  "LDG_DRAM"): {32: 0.276, 64: 0.521, 128: 1.000, 256: 1.990},
    ("b300",  "STG_DRAM"): {32: 0.247, 64: 0.502, 128: 1.000, 256: 1.936},
}

# Certified sub-instruction energy & SMSP queue constants (RD8 Fronts T, U, S + RD10/RD11/RD12)
SUBINSN_PHYSICS: dict[str, dict[str, Any]] = {
    "sm120": {
        "reuse_hit_save": 25.33,           # RD11 BB-SM120-3.2: 1 RF read = -25.33 pJ_dyn (3x.reuse = -113.87 pJ)
        "reuse_3x_save_pj": 113.87,
        "rf_write_pj": 29.0,
        "pure_rf_wb_pj": 7.06,             # RD12 EE-SM120-2B (LOP3-matched pure 32b RF writeback)
        "pure_smem_cell_wb_pj_d05": 0.96,  # RD12 EE-SM120-2B (0.92..1.01 pJ @ delta_XOR=0.50)
        "extra_3rd_read_pj": 28.0,
        "bank_conflict_cy_pj": 43.0,
        "yield_rfc_flush_pj": 98.5,        # RD11 BB-SM120-1.3a (+65.0..+132.1 pJ_dyn @ W=1 S03/S04)
        "mov_imm_save_pj": 58.0,
        "imad_wide_mult": 2.068,
        "ldgsts_rf_bypass_l2": 4200.0,
        "ldgsts_rf_bypass_dram": 11799.0,
        "setd_slopes_per_dxor": {
            "FFMA": 140.0, "FADD": 120.0, "FMUL": 130.0, "FHFMA": 125.0,
            "IMAD": 100.0, "IADD3": 100.0, "SHFL": 180.0, "MUFU": 80.0,
        },
        "setd_tc_intra_exp_frac": 0.112,
        "mio_q_hw": 5,                     # RD12 EE-SM120-3B: M=5->6 cliff (Q_hw=5..6)
        "ldcu_q_hw": 4,
        "sfu_q_hw": 2,
        "bra_nt_pj": 14.3,
        "bra_tk_pj": 23.6,
        "div50_pj": 385.0,
        # RD14 KK-S5 & LL-S9 (provenance: explorer_only_sm120)
        "rd14_provenance": "explorer_only_sm120",
        "y0_rfc_flush_total_pj": 230.39,
        "y0_rfc_flush_rf_sram_pj_range": (63.02, 89.50),
        "y0_rfc_flush_rf_sram_share_range": (0.27, 0.39),
        "y0_rfc_flush_serial_share_range": (0.61, 0.73),
        "eeo_reuse_1hit_save_pj": 26.5,
        "eeo_reuse_2hit_save_pj_range": (79.98, 95.98),
        "eeo_reuse_pj_per_lane_range": (1.25, 1.50),
        "entropy_data_switch_frac_range": (0.600, 0.721),
    },
    "b300": {
        "reuse_hit_save": 23.253,          # RD11 BB-B300-11: 1 RF read = -23.253 pJ_dyn (3x.reuse = -112.53 pJ)
        "reuse_3x_save_pj": 112.53,
        "rf_write_pj": 27.3,
        "pure_rf_wb_pj": 9.501,            # RD12 EE-B300-2.6 (16 ATOMS.ADD + 8 LOP3 matched, p=0.00010)
        "pure_smem_cell_wb_pj_per_bit": 0.028,  # RD12 EE-B300-2.7 (+0.426 d=0.5 / +0.887 d=1.0)
        "rf_return_bus_pj_per_bit": 0.145, # RD12 EE-B300-2.7 (~0.14-0.15 pJ/bit)
        "extra_3rd_read_pj": 25.0,
        "bank_conflict_cy_pj": 35.0,
        "yield_rfc_flush_pj": 98.8,        # RD11 BB-B300-7 (+98.83 S03 / +98.80 S04 pJ_dyn @ W=1 iso-IPC)
        "mov_imm_save_pj": 53.0,
        "imad_wide_mult": 2.084,
        "ldgsts_rf_bypass_l2": 4882.0,
        "ldgsts_rf_bypass_dram": 6373.0,
        "setd_slopes_per_dxor": {
            "FFMA": 180.0, "FADD": 150.0, "FMUL": 160.0, "FHFMA": 160.0,
            "IMAD": 150.0, "IADD3": 150.0, "SHFL": 300.0, "MUFU": 100.0,
        },
        "setd_tc_intra_exp_frac": 0.184,
        "mio_q_hw": 14,                    # RD12 EE-B300-3.3: FIXED stale 10 -> exact Q_hw = 14!
        "ldcu_q_hw": 4,
        "sfu_q_hw": 3,
        "utchmma_q_hw": 7,
        "bra_nt_pj": 11.3,
        "bra_tk_s05_pj": 23.1,             # RD11 BB-B300-9: legal [Y:S05] = 22.2-24.0 pJ_dyn
        "bra_tk_s01_pj": 57.9,             # RD11 BB-B300-9: under-scheduled [Y:S01] = +141.3% wrong-path!
        "div50_pj": 368.7,
        # RD14 KK-9, LL-15 & LL-16 (provenance: blind_certified_b300; Red-Team corrected RF-SRAM split!)
        "rd14_provenance": "blind_certified_b300",
        "y0_rfc_flush_total_pj": 303.31,   # RD14 KK-9: bank-conflicted EEE 2x2 DiD
        "y0_rfc_flush_rf_sram_pj_range": (73.36, 111.40),   # 25-37% RF-SRAM + collector (NOT <2%!)
        "y0_rfc_flush_rf_sram_share_range": (0.25, 0.37),
        "y0_rfc_flush_serial_share_range": (0.63, 0.75),    # 63-75% bank serialization (NOT ~98%!)
        "eeo_reuse_1hit_save_pj": 25.52,   # RD14 LL-16: IMAD 1-hit pure EEO .reuse
        "eeo_reuse_2hit_save_pj_range": (69.41, 70.79),     # RD14 LL-16: IDP4A/PRMT 2-hit pure EEO
        "eeo_reuse_pj_per_lane_range": (0.80, 1.11),
        "entropy_data_switch_frac_range": (0.627, 0.908),   # RD14 LL-15: 0x0 -> delta_XOR=0.50
    },
}

# RD9 Wave 5 + RD14 Wave 10 RedTeam Certified & Corrected Special-Value Multipliers
SPECIAL_VALUE_MULT_CERTIFIED: dict[str, dict[str, dict[str, float]]] = {
    "sm120": {
        "FFMA": {
            "zero": 0.397, "subnorm": 0.529, "subnorm_ftz": 0.488, "inf": 0.455, "qnan": 0.486,
            # RD14 MM-SM120 GPU 6 clean-room raw (provenance: clean_room_gpu6_sm120)
            "ftz_sub_in_vs_rn_sub_in": 0.6536,          # -34.64% (-104.56 pJ)
            "ftz_sub_in_no_ovf_vs_rn": 0.5813,          # -41.87% (-137.68 pJ)
            "ftz_sub_out_vs_rn_sub_out": 0.8270,        # -17.30% (-50.19 pJ)
            "zero_in_vs_rn_sub_in": 0.5506,             # -44.94%
            "sat_pure_gate_mult": 1.000,                # +0.70% null (p=0.653)
        },
        "HFMA2_FP16": {
            "zero": 0.556, "subnorm": 0.818, "subnorm_ftz": 0.711, "inf": 0.628, "qnan": 0.666,
            # RD14 MM-SM120 GPU 6 clean-room raw (provenance: clean_room_gpu6_sm120)
            "ftz_sub_in_vs_rn_sub_in": 0.6931,          # -30.69% (-98.90 pJ)
            "ftz_sub_out_vs_rn_sub_out": 0.8497,        # -15.03% (-46.34 pJ)
            "zero_in_vs_rn_sub_in": 0.5981,             # -40.19%
        },
        "HFMA2_BF16": {
            "zero": 0.609, "subnorm": 0.843, "qnan": 0.709,
            "vs_fp16x2_norm50": 0.9322,                 # -6.78% (-26.07 pJ, GPU 6 clean-room)
        },
        "MUFU_EX2":        {"zero": 0.309, "sub_in": 0.293, "neg_127": 0.713, "neg_128": 0.314, "sub_out_m130": 0.258, "neg_inf": 0.181, "qnan": 0.203},
        "MUFU_RCP":        {"zero": 0.197, "sub_in": 0.253, "pos_inf": 0.283, "qnan": 0.380},
        "HMMA_BF16":       {"zero": 0.321, "subnorm": 0.460, "inf": 0.321, "qnan": 0.368},
        "QMMA_SF_E4M3":    {"zero_sf00": 0.225, "zero": 0.337, "qnan": 0.242, "subnorm": 0.880, "sf_00": 0.826, "sf_FF": 0.862},
        "OMMA_SF_NVFP4":   {"zero_sf00": 0.248, "zero": 0.271, "zero_sf7F": 0.486, "subnorm_pm": 0.684, "sf_00": 0.730, "sf_7F": 0.825},
        "QMMA_SF_SP_E4M3": {"zero": 0.337, "sp_unif_nan_vs_rand": 0.507},
    },
    "b300": {
        "FFMA": {
            "zero": 0.332, "subnorm": 0.539, "subnorm_ftz": 0.462, "inf": 0.416, "qnan": 0.430,
            # RD14 MM-6/7/8 Red-Team corrected full-mantissa B300 (provenance: blind_certified_b300)
            "sub_in_vs_norm50": 0.8934,                 # -10.66% (full 23b b; NOT -19.75%!)
            "ftz_sub_in_vs_rn_sub_in": 0.6293,          # -37.07% (-125.15 pJ; NOT -42.30%!)
            "ftz_sub_out_vs_rn_sub_out": 0.8595,        # -14.05% (-39.93 pJ)
            "ovf_fltmax_vs_inf": 1.0181,                # +1.81% (+4.39 pJ; NOT +3.48%!)
            "sat_pure_gate_mult": 1.000,                # -0.21% null (p=0.807)
            "sat_active_clamp_ovf": 0.6929,             # -30.71%
        },
        "FFMA2":           {"zero": 0.333, "subnorm": 0.544, "inf": 0.413, "qnan": 0.412},
        "HFMA2_FP16": {
            "zero": 0.476, "subnorm": 0.825, "subnorm_ftz": 0.695, "inf": 0.602, "qnan": 0.638,
            # RD14 MM-6/7 B300 (provenance: blind_certified_b300)
            "ftz_sub_in_vs_rn_sub_in": 0.6352,          # -36.48% (-147.63 pJ)
            "ftz_sub_out_vs_rn_sub_out": 0.8847,        # -11.53% (-39.06 pJ)
            "sat_pure_gate_mult": 1.000,                # -0.43% null (p=0.402)
        },
        "HFMA2_BF16": {
            "zero": 0.550, "subnorm": 0.851, "qnan": 0.689,
            # RD14 MM-6/8 Red-Team corrected B300 (provenance: blind_certified_b300)
            "vs_fp16x2_norm50": 0.9524,                 # -4.76% (-22.25 pJ; NOT -6.85%!)
            "relu_pure_gate_mult": 1.0112,              # +1.12% (+3.83 pJ, n=8)
            "relu_active_clamp_ovf": 0.7500,            # -25.00%
        },
        "DFMA": {
            # RD14 MM-5/8 Red-Team corrected full 52b-b B300 (provenance: blind_certified_b300)
            "sub_in_vs_norm50": 0.9589,                 # -4.11% (-86.39 pJ; NOT -19.76%!)
            "ovf_vs_norm50": 0.7927,                    # -20.73%
            "rounding_mode_mult": 1.000,                # zero-drift null (p>=0.518)
        },
        "QFMA4_E4M3":      {"zero": 0.370, "subnorm": 0.561, "qnan": 0.533},
        "MUFU_EX2":        {"zero": 0.334, "sub_in": 0.384, "neg_127p5": 0.723, "neg_128p5": 0.440, "neg_130p5": 0.401, "neg_inf": 0.296, "pos_inf": 0.296, "qnan": 0.366},
        "MUFU_RCP":        {"zero": 0.335, "sub_in": 0.312, "pos_inf": 0.264, "qnan": 0.330},
        "UTCHMMA_BF16":    {"zero": 0.225, "subnorm_pos": 0.467, "subnorm_pm": 0.608, "inf": 0.243, "qnan": 0.278},
        "UTCQMMA_E4M3":    {"zero_sf00": 0.221, "zero": 0.245, "qnan": 0.280, "subnorm_pos": 0.499, "subnorm_pm": 0.806, "sf_00": 0.758, "sf_FF": 0.840},
        "UTCOMMA_NVFP4":   {"zero": 0.261, "subnorm_pm": 0.681, "sf_00": 0.703, "sf_7F": 0.845},
        "UTCOMMA_MX96":    {"zero": 0.257, "subnorm_pm": 0.674, "sf_00": 0.761, "sf_FF": 0.881},
        "UTCQMMA_SP_E4M3": {"sp_unif_nan_vs_rand": 0.389, "sp_unif_const1_vs_rand": 0.361, "sp_pm_nan_vs_rand": 0.660},
    },
}

# Universal Blackwell A-Stationary / B-Streaming Spatial Ratios (RedTeam-P #3 + RD11 CC-3e/4a)
TC_BA_SPATIAL_RATIO: dict[str, dict[str, float]] = {
    "sm120": {
        "HMMA_BF16": 2.55,
        "HMMA_BF16_RAW": 21.17,          # RD11 CC-SM120-4a (B > A asymmetry on SM120)
        "IMMA_S8": 3.09,                 # RD11 CC-SM120-4a (full-rate 885 TOPS, 16.125c)
        "OMMA_SF_NVFP4": 2.95,
        "QMMA_SF_E4M3": 4.43,
    },
    "b300": {
        "HMMA_BF16_PER_BIT": 1.0,        # RD11 CC-B300-3e: 1:1 per-bit symmetric (0.35 W/bit, p=0.631 NULL!)
        "IMMA_S8": 1.0,                  # RD11 CC-B300-3d: 4x-throttled 65c / 151 TOPS, A/B NULL
        "UTCQMMA_SMEM_KMAJ": 29.1,
        "UTCQMMA_SMEM_MNMAJ": 32.1,
        "UTCQMMA_TMEM_A": 93.4,
        "UTCQMMA_ACOLLECTOR": 208.5,
    },
}

# RD10 Certified 128-Bit Aligned-Quad URF Law (UR[4k..4k+3], replaces obsolete 64b-pair model)
URF_QUAD_LAWS: dict[str, dict[str, Any]] = {
    "sm120": {
        "formula": "max(1, #q)",
        "base_alu_cy": 1,
        "umov_cy": 1,
        "min_conflict_quads": 2,
        "uffma_1q_wops_cy": 0.851,
        "uffma_1q_pj_dyn_win_x": 7.99,
        "uffma_1q_pj_tot_win_x": 1.86,
        "uffma_1q_tdp_tput_gain_pct": 30.3,
    },
    "b300": {
        "formula": "max(2, #q)",
        "base_alu_cy": 2,
        "umov_cy": 1,
        "min_conflict_quads": 3,
        "le2q_wops_cy": 0.4657,
        "3q_wops_cy": 0.3199,
        "2q_vs_3q_gain_pct": 45.6,
    },
}

# RD10 Certified Cluster Domain Topologies (exact integer sum floor(B * N_g / C) over N_g >= C)
CLUSTER_DOMAINS: dict[str, dict[str, Any]] = {
    "sm120": {
        "domains": (14, 14, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16),  # 10x16 + 2x14 = 188 SMs
        "total_sms": 188,
        "cluster_ctas_per_sm_cap": 2,   # Unbreakable 2 CTAs/SM cap even at clusterDim=(1,1,1)!
    },
    "b300": {
        "domains": (18, 18, 18, 18, 2, 2, 20, 20, 20, 10, 2),         # 76 Die0 + 72 Die1 = 148 SMs
        "total_sms": 148,
        "tmem_cols_per_sm": 512,
        "relinquish_non_cluster_max_ctas": 16,
        "relinquish_cluster_max_ctas": 8,
    },
}

# RD10/RD11 Certified STL L2 Write-Through Wall & True k* Spill-vs-Occupancy Crossovers
STL_L2_WALL_AND_KSTAR: dict[str, dict[str, Any]] = {
    "sm120": {
        "stl_l2_wall_tb_s": 4.11,
        "stl_1sm_b_cy": 32.0,
        "stl_tpc_b_cy": 16.0,
        "stl_chip_b_cy_sm": 7.84,
        "ldl_128_b_cy": 128.0,
        "ldl_32_b_cy": 64.0,
        "stl_to_ldl_energy_x": 11.15,
        "stg_beats_stl": True,
        "carveout_spill_cliff_kb": 24,
        "carveout_default_mshr_kb": 8,
        "carveout_maxl1_mshr_kb": 64,
        "k_star": {"ldg": 12, "hmma": 1, "ffma": 0, "ser_ffma": 0},
    },
    "b300": {
        "stl_l2_wall_tb_s": 8.71,
        "stl_1sm_b_cy": 32.0,
        "ldl_128_b_cy": 128.0,
        "ldl_32_b_cy": 128.0,
        "stl_to_ldl_pj_dyn_x": 9.12,
        "stg_beats_stl": True,
        "carveout_spill_cliff_kb": 24,
        "carveout_default_mshr_trap_kb": (98, 113),
        "carveout_maxl1_mshr_kb": 196,
        "k_star": {"hbm3e": 16, "hmma": 3, "ffma": 1, "ser_ffma": 4},
    },
}

# RD11/RD12/RD13 Certified L2 Promotion Inversion & Return-Pipe Laws
L2_PROMOTION_LAWS: dict[str, dict[str, Any]] = {
    "sm120": {
        "default_fetch_bytes": 32,
        "ltc128b_regular_gain_x": (2.10, 3.00),
        "ltc128b_sparse_bw_pct": -23.98,
        "ltc128b_sparse_pj_pct": 32.53,
        "l2_return_b_cy_sm": 32.0,
        "l2_miss_cross_row_greq_s": 19.33,
        "open_row_32b_greq_s": 55.02,
        "tma_1d_slots": 15,  # RD13 HH-SM120-2b: 14 physical (8 active + 6 FIFO) + 1 issue skid; SYNCS = 0 slots!
        "syncs_arrive_trans64_tma_slots": 0,
        "gather4_32b_none_gbs": 482.77,
        "gather4_32b_l2_64b_pj_pct": 5.77,
        "gather4_32b_l2_128b_pj_pct": 21.71,
        "gather4_128b_dram_gbs": 1775.5,
        "gather4_512b_dram_gbs": 1960.5,
    },
    "b300": {
        "default_fetch_bytes": 128,
        "ltc128b_is_noop": True,
        "ltc64b_open_row_gain_pct": 47.39,
        "ltc64b_open_row_pj_pct": -33.27,
        "ltc64b_sparse_pj_pct": -17.27,
        "ltc64b_real_pagedkv_gain_pct": 49.73,
        "ltc64b_real_pagedkv_pj_pct": -29.20,
        "ltc64b_real_fp8_moe_gain_pct": 45.30,
        "ltc64b_real_fp8_moe_pj_pct": -27.41,
        "ltc64b_real_cross_row_power_save_w": (-137.4, -142.6),
        "gather4_l2_64b_32b_gbs": 1589.4,
        "gather4_l2_64b_32b_pj_b": 453.77,
        "gather4_l2_64b_32b_pj_delta_pct": -22.36,
        "gather4_l2_64b_32b_power_save_w": -178.9,
        "gather4_l2_64b_64b_gbs": 3178.8,
        "gather4_l2_64b_64b_pj_b": 237.63,
        "gather4_none_128b_gbs": 6236.0,
        "gather4_none_512b_gbs": 7080.9,
        "gather4_l2_256b_bw_penalty_pct": -24.07,
        "l2_return_b_cy_sm": 128.0,
        "l2_miss_greq_s": 50.9,
        "tma_1d_slots": 128,  # RD13 HH-B300-1b: exact 128 TMA2D vs 120-122 GATHER4; SYNCS = 0 slots!
        "syncs_arrive_trans64_tma_slots": 0,
    },
}

# RD11 Certified L0/L1 I-Cache & PC % 128 Crossing Laws
ICACHE_L0_LAWS: dict[str, dict[str, Any]] = {
    "sm120": {
        "l0_bytes": 4096,
        "l0_ibuf_spill_base": 4336,
        "l1_tpc_bytes": 65536,
        "l15_gpc_bytes": 131072,
        "pc128_crossing_slots": (0x60, 0x70),
        "bra_min_stall": 1,
    },
    "b300": {
        "l0_bytes": 6144,
        "l0_ibuf_spill_base": 5888,
        "l1_tpc_bytes": 32768,
        "l15_gpc_bytes": 131072,
        "streaming_fill_cy": 11.02,
        "pc128_crossing_slots": (0x60, 0x70),
        "bra_min_stall": 4,
    },
}

# RD12 Certified Active SMEM Bank Clock-Gating, Broadcast Super-BW, & CuTe XOR-Swizzle Laws
SMEM_BANK_CLOCK_GATING: dict[str, dict[str, Any]] = {
    "sm120": {
        "lds32_linear_pj_b": (7.295, 0.935),     # 7.295 + 0.935 * K (R^2 = 0.99875)
        "lds128_linear_pj_b": (5.893, 0.911),    # 5.893 + 0.911 * K_p (R^2 = 0.99548)
        "sts32_k32_over_k1_dyn": 5.69,
        "sram_read_pj_b": 2.29,
        "sram_write_pj_b": 1.55,
        "lds128_bcast32_b_cy": 245.78,
        "lds128_bcast16_b_cy": 244.52,
        "lds128_bcast32_pj_b": 3.64,
        "lds64_bcast32_b_cy": 128.0,
        "xor_swizzle_alu_pj_b": 0.59,
        "xor_swizzle_breakeven_tot_kp": 2,
        "xor_swizzle_breakeven_dyn_kp": 4,
        "smem_partition_bit": 16,
        "smem_partition_bytes": 65536,
    },
    "b300": {
        "lds32_linear_pj_b": (6.872, 0.597),     # 6.872 + 0.597 * K (R^2 = 0.99835)
        "lds128_linear_pj_b": (5.556, 0.654),    # 5.556 + 0.654 * K_p (R^2 = 0.99890)
        "sts32_k32_over_k1_dyn": 5.45,
        "sram_read_pj_b": 1.27,
        "sram_write_pj_b": 1.54,
        "lds128_bcast32_b_cy": 252.77,
        "lds128_bcast16_b_cy": 252.72,
        "lds128_bcast2_8_diffb_b_cy": 251.87,    # Adjacent lane-pair merger addr[2k]==addr[2k+1]
        "lds128_bcast32_pj_b": 3.501,
        "lds64_bcast32_b_cy": 254.51,            # 1.0058c, 76.31 TB/s @ W=16
        "xor_swizzle_alu_pj_b": 0.456,
        "xor_swizzle_breakeven_tot_kp": 2,
        "xor_swizzle_breakeven_dyn_addr_kp": 2,
        "xor_swizzle_breakeven_static_dyn_kp": 4,
        "smem_partition_bit": 17,
        "smem_partition_bytes": 131072,
    },
}

# RD11 Certified MUFU / DMMA / IMMA.S8 / FFMA2 / B300 HMMA 1:1 Physics Constants
MUFU_AND_MMA_PHYSICS: dict[str, dict[str, Any]] = {
    "sm120": {
        "mufu_pre_lut_floor_pj": (218.7, 234.0),
        "mufu_tanh_early_out_abs_x": 8.0,
        "mufu_sin_cos_staircase_exp": (23, 24, 25),
        "mufu_ex2_f32_decay_w_per_bit": 2.2,
        "mufu_ex2_bf16x2_fa_tdp_pct": -3.81,
        "dmma_cy": 584.0,
        "dmma_pj_dyn_vs_dfma_pct": -75.2,
        "imma_s8_cy": 16.125,
        "imma_s8_tops": 885.1,
        "imma_s8_ba_ratio": 3.09,
        "hfma2_f16_tdp_gain_pct": 23.7,
        "hfma2_bf16_tdp_gain_pct": 29.3,
    },
    "b300": {
        "mufu_ex2_scalar_rate_lat_cy": (4.0, 14.0),
        "mufu_ex2_packed_rate_lat_cy": (8.0, 18.0),
        "mufu_other_rate_lat_cy": (8.0, 18.0),
        "mufu_ex2_bf16x2_fa_serial_gain_pct": 11.12,
        "mufu_ex2_bf16x2_pj_dyn_signed_pct": -40.5,
        "mufu_ex2_bf16x2_pj_dyn_unit_pct": -55.5,
        "ffma2_ur_cy": 2.001,
        "ffma2_ur_pj_dyn_pct": -22.86,
        "ffma2_0pct_reuse_cy": 3.002,
        "ffma2_0pct_reuse_pj_dyn_pct": 54.50,
        "dmma_cy": 584.0,
        "dmma_pj_dyn_vs_dfma_pct": -87.6,
        "imma_s8_cy": 65.0,
        "imma_s8_tops": 151.4,
        "hmma_bf16_per_bit_symmetry": 1.0,
        "hmma_bf16_w_per_bit": 0.35,
        "cvt_rn_vs_rs_e2m1_speedup": 1.48,
        "cvt_rs_vs_sw_sr_speedup": (2.67, 4.55),
    },
}

# RD13 (Wave 9: HH/II/JJ) Certified Special-Register Atlas (ZERO KILLED Claims!)
# Both SM120 and B300 have TWO disjoint 0.500 wops/cy/SM SM-centralized special-reg pipes:
#   1. SM Uniform Sysreg (`S2R_UNI` 25c + `S2UR` 34-35c, serialized with each other)
#   2. SM MIO/LSU (`S2R_LANE` 27c SM120 / 32c B300, serialized with `LDS`, parallel w/ Uniform!)
SPECIAL_REG_PHYSICS: dict[str, dict[str, Any]] = {
    "sm120": {
        "cs2ur_present": True,
        "cs2ur_32_pj_dyn": 31.4,
        "cs2ur_64_pj_dyn": 33.6,
        "cs2ur_vs_cs2r_pj_dyn_win_32_x": 3.07,
        "cs2ur_vs_cs2r_pj_dyn_win_64_x": 3.09,
        "cs2ur_wops_per_cy_sm": 3.784,
        "cs2ur_uiadd3_lat_cy": 4,
        "cs2ur_umov_mov_lat_cy": 6,          # Symmetric UR_lo == UR_hi P0 S=4..5 stale-read hazard!
        "cs2r_32_pj_dyn": 96.2,
        "cs2r_64_pj_dyn": 103.8,
        "cs2r_32_wops_per_cy_sm": 3.784,
        "cs2r_64_wops_per_cy_sm": 3.784,
        "cs2r_32_lat_cy": 4,
        "cs2r_64_lat_lo_cy": 6,              # Symmetric lo=6, hi=6 (S=5 STALE on BOTH halves!)
        "cs2r_64_lat_hi_cy": 6,
        "s2r_uni_lat_cy": 25.0,
        "s2r_uni_stall_fresh_cy": 23,
        "s2r_uni_wops_per_cy_sm": 0.500,
        "s2r_uni_pj_dyn": 112.5,
        "s2r_uni_pipe": "SM_UNIFORM_SYSREG",
        "s2r_lane_lat_cy": 27.0,
        "s2r_lane_stall_fresh_cy": 26,
        "s2r_lane_wops_per_cy_sm": 0.500,
        "s2r_lane_laneid_pj_dyn": 297.4,
        "s2r_lane_tidx_pj_dyn": 336.3,
        "s2r_lane_pipe": "SM_MIO_LSU",
        "s2r_lane_serializes_with_lds": True,
        "s2ur_lat_cy": 35.0,
        "s2ur_stall_fresh_cy": (27, 29, 30), # UIADD3 / MOV R,UR / UMOV
        "s2ur_wops_per_cy_sm": 0.500,
        "s2ur_pj_dyn": 77.2,
        "s2ur_pipe": "SM_UNIFORM_SYSREG",
        "s2ur_serializes_with_s2r_uni": True,
        "s2r_uni_and_lane_parallel": True,
    },
    "b300": {
        "cs2ur_present": False,              # ABSENT from sm_103a ISA!
        "cs2r_32_wops_per_cy_sm": 2.000,     # Shared INT32 ALU pipe (IADD3)
        "cs2r_64_wops_per_cy_sm": 2.000,     # ZERO 2-reg writeback throughput tax!
        "cs2r_32_lat_cy": 4,
        "cs2r_64_lat_lo_cy": 6,              # Symmetric lo=6, hi=6 (S=5 STALE on BOTH halves!)
        "cs2r_64_lat_hi_cy": 6,
        "s2r_uni_lat_cy": 25.0,
        "s2r_pool_sz_lat_cy": 28.0,
        "s2r_uni_stall_fresh_cy": 22,
        "s2r_uni_wops_per_cy_sm": 0.500,
        "s2r_uni_pipe": "SM_UNIFORM_SYSREG",
        "s2r_lane_lat_cy": 32.0,             # +7.0c SLOWER than uniform; hard-caps at 0.500/SM MIO/LSU!
        "s2r_lane_stall_fresh_cy": 23,
        "s2r_lane_wops_per_cy_sm": 0.500,
        "s2r_lane_pipe": "SM_MIO_LSU",
        "s2r_lane_serializes_with_lds": True,
        "s2ur_uiadd3_lat_cy": 34.0,
        "s2ur_vec_lat_cy": 35.0,
        "s2ur_lat_cy": 35.0,
        "s2ur_stall_fresh_cy": (25, 27),
        "s2ur_wops_per_cy_sm": 0.500,
        "s2ur_pipe": "SM_UNIFORM_SYSREG",
        "s2ur_serializes_with_s2r_uni": True,
        "s2r_uni_and_lane_parallel": True,
    },
}

# RD13 Certified Named Barrier Fabric & Discrete 4-Warp SMSP Staircase (`ceil(W/4)`)
BARRIER_PHYSICS: dict[str, dict[str, Any]] = {
    "sm120": {
        "controller_arrivals_per_cy_sm": 0.50,
        "num_barriers": 16,
        "bar_sync_base_cy": 12.16,
        "bar_sync_per_warp_cy": 2.00,
        "membar_cta_tax_cy": 6.00,
        "bar_sync_w32_nj_tot": 25.4,
        "bar_sync_w32_nj_dyn": 4.52,
        "mbar_wrp_w32_nj_tot": 146.0,
        "mbar_wrp_w32_nj_dyn": 52.4,
        "bar_vs_mbar_pj_tot_win_x": (3.61, 5.75),
        "bar_vs_mbar_pj_dyn_win_x": (4.97, 11.57),
        "bar_clock_gate_below_nop_w": -24.6,
        "bar_red_popc_w32_nj_tot": 61.2,
        "bar_red_popc_w32_nj_dyn": 16.7,
        "bar_red_popc_vs_sw_pj_dyn_win_x": (4.86, 5.33),
        "bar_red_popc_vs_sw_pj_tot_win_x": (2.24, 2.49),
        "bar_red_popc_staircase_warps": 4,
        "bar_red_popc_tier_jumps_cy": {5: 9.13, 9: 16.22},
        "mbar_test_wait_w32_livelock_cy": 5038.0,
        "nanosleep_syncs_penalty_w": 25.1,
    },
    "b300": {
        "controller_arrivals_per_cy_sm": 0.50,
        "num_barriers": 16,
        "bar_sync_imm_base_cy": 12.66,
        "bar_sync_reg_base_cy": 24.70,
        "bar_sync_reg_tax_cy": 12.00,
        "bar_sync_per_warp_cy": 2.00,
        "k16_scaling_x": 17.4,
        "k16_popc_scaling_x": 13.6,
        "bar_sync_pj_tot": 7088.0,
        "mbar_pj_tot": 28312.0,
        "bar_vs_mbar_pj_tot_win_x": 3.99,
        "bar_clock_gate_below_nanosleep0_w": -25.9,
        "bar_red_popc_vs_mbar_pj_tot_pct": -23.4,
        "bar_red_popc_vs_vote_sts_pj_tot_pct": -13.4,
        "bar_red_popc_vs_vote_sts_power_w": -107.6,
        "bar_red_popc_staircase_warps": 4,
        "bar_red_popc_tier_jumps_cy": {5: 9.31, 9: 14.81, 13: 10.98, 17: 12.30, 25: 11.26},
        "bar_arrive_imm_tier_jumps_cy": {5: 4.75, 9: 5.11},
        "bar_arrive_large_w_base_cy": 4.5,
    },
}

# RD13 Certified USETMAXREG Tile-Table Allocator & Ungated Spin Power Leak
USETMAXREG_PHYSICS: dict[str, dict[str, Any]] = {
    "sm120": {
        "granule_regs": 8,
        "external_fragmentation": False,
        "dec_net_cy": 60.0,
        "inc_base_cy": 37.0,
        "inc_step_regs": 32,
        "fail_try_alloc_resolve_cy": 14.0,   # ~13.5-14c (NO 64.4c backoff!)
        "spin_loop_period_cy": (31.0, 35.0),
        "ungated_spin_leak_sleep_w": 44.07,
        "ungated_spin_leak_sleep_mw_per_wg": 234.4,
        "ungated_spin_leak_ffma_w": 32.48,
        "ungated_spin_leak_ffma_mw_per_wg": 172.8,
        "ungated_spin_ffma_slowdown_pct": 3.02,
        "three_wg_ctapool_cap": 504,
    },
    "b300": {
        "granule_regs": 8,
        "external_fragmentation": False,
        "dec_net_cy": 53.0,
        "inc_base_cy": 22.0,                 # 0.00c residual through N=256 (NO +17c jump!)
        "inc_step_regs": 32,
        "fail_try_alloc_resolve_cy": 12.5,   # ~12-13c (NO 45c backoff!)
        "ungated_spin_leak_1cta_w": 21.12,
        "ungated_spin_leak_1cta_mw_per_wg": 142.7,
        "ungated_spin_leak_2cta_w": 29.63,
        "ungated_spin_leak_ffma_w": 13.76,
        "three_wg_ctapool_cap": 504,
    },
}

# RD13 Certified Advanced TMA Queue, 4x B300 G2S Port, im2col, OOB & 7-Swizzle Physics
TMA_ADVANCED_PHYSICS: dict[str, dict[str, Any]] = {
    "sm120": {
        "syncs_arrive_trans64_slots": 0,
        "queue_physical_entries": 14,
        "queue_active_entries": 8,
        "queue_fifo_entries": 6,
        "issue_skid_latch": 1,
        "tma2d_unrolled_slots": 15,
        "tma2d_loop_slots": 14,
        "gather4_slot_drop_min_row_bytes": 256,
        "rank3d_plus_slot_drop": 1,
        "g2s_port_b_per_cy_sm": 31.8,
        "s2g_port_b_per_cy_sm": 31.8,
        "g2s_to_s2g_ratio": 1.0,
        "im2col_cy_per_pixel": 1.000,
        "im2col_min_channels_bytes": 64,
        "hardware_swizzle_cost_pct": 0.0,
        "smem_min_align_bytes": 128,
        "mbar_expect_tx_max_single_bytes": (1 << 20) - 1,
        "mbar_expect_tx_max_cum_bytes": 1 << 20,
        "scatter4_live": True,
        "utmapf_gather4_live": True,
        "w128_live": False,
        "scatter4_32b_l2_gbs": 4496.8,
        "gather4_128b_l2_gbs": 5668.4,
        "gather4_32b_cold_gbs": 482.77,
        "oob_100_cold_gbs": 5624.5,
        "oob_75_cold_2gib_gbs": 4170.5,
    },
    "b300": {
        "syncs_arrive_trans64_slots": 0,
        "tma2d_queue_slots": 128,
        "gather4_queue_slots": (120, 122),   # 480-488 concurrent irregular rows/SM
        "g2s_port_b_per_cy_sm": 125.9,       # 4x SM120 (4:1 G2S:S2G), 1 row/cy * min(box_w, 128 B)!
        "s2g_port_b_per_cy_sm": 31.9,
        "g2s_to_s2g_ratio": 4.0,
        "im2col_cy_per_pixel": 1.000,
        "im2col_min_channels_bytes": 64,
        "optimal_box_width_bytes": 128,
        "hardware_swizzle_cost_pct": 0.0,
        "smem_min_align_bytes": 128,
        "mbar_expect_tx_max_single_bytes": (1 << 20) - 1,
        "mbar_expect_tx_max_cum_bytes": 1 << 20,
        "scatter4_live": True,
        "utmapf_gather4_live": True,
        "w128_live": True,
        "w128_l2_gbs": 18940.6,
        "w128_l2_pj_b": 39.74,
        "w128_hbm3e_gbs": 7224.9,
        "w128_hbm3e_pj_b": 148.30,
        "gather4_128b_l2_batched_gbs": 15503.3,
        "gather4_128b_l2_batched_pj_b": 45.57,
        "scatter4_32b_l2_batched_gbs": 5308.1,
        "scatter4_128b_l2_gbs": 8287.8,
        "scatter4_512b_hbm3e_gbs": 6281.6,
        "oob_100_c128_gbs": 23904.7,
        "oob_100_c128_pj_b": 24.44,
        "oob_100_c64_gbs": 14080.0,
        "oob_75_c64_cold_4gib_gbs": 15877.5,
    },
}

TMA_SWIZZLE_MODES: dict[str, dict[str, Any]] = {
    "SWZ_NONE":         {"enum": 0, "w2": 0x00000010, "g2s_legal": True,  "s2g_legal": True,  "min_align_bytes": 128,  "swz_cost_pct": 0.0},
    "SWZ_32B":          {"enum": 1, "w2": 0x00002010, "g2s_legal": True,  "s2g_legal": True,  "min_align_bytes": 256,  "swz_cost_pct": 0.0},
    "SWZ_64B":          {"enum": 2, "w2": 0x00004010, "g2s_legal": True,  "s2g_legal": True,  "min_align_bytes": 512,  "swz_cost_pct": 0.0},
    "SWZ_128B":         {"enum": 3, "w2": 0x00006010, "g2s_legal": True,  "s2g_legal": True,  "min_align_bytes": 1024, "swz_cost_pct": 0.0},
    "ATOM_32B":         {"enum": 4, "w2": 0x00086010, "g2s_legal": True,  "s2g_legal": True,  "min_align_bytes": 512,  "swz_cost_pct": 0.0},
    "ATOM_32B_FLIP_8B": {"enum": 5, "w2": 0x00106010, "g2s_legal": True,  "s2g_legal": False, "min_align_bytes": 512,  "swz_cost_pct": 0.0},
    "ATOM_64B":         {"enum": 6, "w2": 0x00186010, "g2s_legal": False, "s2g_legal": True,  "min_align_bytes": 256,  "swz_cost_pct": 0.0},
}

# RD13 Front II Certified Real B300 tcgen05 & LDG.E.LTC64B Production Payoffs
B300_TCGEN05_PRODUCTION_PAYOFFS: dict[str, dict[str, Any]] = {
    "relinquish_alloc_permit": {
        "bf16_tdp_tflops": 617.4,
        "fp8_tdp_tflops_sustained": 1028.5,
        "fp8_tdp_tflops_burst": 1057.4,
        "lean_baseline_gain_pct": (32.0, 47.6),
        "full_baseline_gain_pct": (32.3, 88.7),
        "lean_pj_flop_pct": (-2.76, -25.71),
        "ctas_per_sm_128col": 4,
        "ctas_per_sm_256col": 2,
    },
    "bit17_cross_half_epilogue": {
        "partition_bit": 17,
        "partition_bytes": 131072,
        "ww_pure_gain_pct": 47.93,
        "ww_pure_pj_b_pct": -14.99,
        "ww_stsm_x2_combo_gain_pct": 65.15,
        "ww_stsm_x2_combo_pj_b_pct": -21.00,
        "rr_gain_pct": 56.30,
        "rr_pj_b_pct": -28.26,
        "ldtm32_sts64_combo_gain_pct": 80.51,
        "ldtm32_sts64_combo_pj_b_pct": -38.19,
        "solo_stsm_x2_gain_pct": 17.79,
        "solo_stsm_x2_b_cy": 127.79,
        "solo_stsm_x2_min_warps_per_smsp": 2,
        "solo_sts64_8b_gain_pct": 9.67,
        "solo_sts64_16b_trap_b_cy": 63.08,
    },
    "ldg_ltc64b_cold_hbm3e": {
        "pagedkv_open_row_gain_pct": 49.73,
        "pagedkv_open_row_pj_b_pct": -29.20,
        "fp8_moe_open_row_gain_pct": 45.30,
        "fp8_moe_open_row_pj_b_pct": -27.41,
        "cross_row_pagedkv_power_save_w": -137.4,
        "cross_row_pagedkv_pj_b_pct": -14.22,
        "cross_row_fp8_moe_power_save_w": -142.6,
        "cross_row_fp8_moe_pj_b_pct": -13.74,
        "ltc128b_is_null": True,
    },
}

# RD14 (Wave 10: Front KK) Certified `bits[124:122]` Scheduler Marks, 4-Class Map & `Y=0` RFC Flush
SCHED_MARK_PHYSICS: dict[str, Any] = {
    "bit_range": (122, 124),
    "hi_word_shift": 58,
    "yield_bit": 109,
    "codes": {0: "NONE", 1: "START", 2: "TILE", 3: "NOOP", 4: "END", 5: "EXEMPT", 6: "NOOP", 7: "NOOP"},
    "bar_defer_arm_min_cycles": 6,
    "b300_bar_defer_before_membar_min_stall": 8,
    "tile_quantizer_formula": "4 * ceil(S / 4) + 0.44",
    "scheduler_hierarchy": ("Priority", "Greedy", "Oldest", "max(hwid)"),
    "b300": {
        "provenance": "blind_certified_b300",
        "class0_pppp": ("UIADD3", "ULOP3", "USEL", "ULEA", "UF2FP", "CREDUX"),
        "class1_bbpp": (
            "UTCHMMA", "UTCQMMA", "UTCOMMA", "UTCHMMA.2CTA", "UTCBAR", "UTCBAR.2CTA",
            "LDTM", "STTM", "BAR.ARV", "BAR.RED", "B2R", "SYNCS", "NANOSLEEP",
            "FENCE.VIEW.ASYNC.S", "@P BRA", "USETMAXREG.TRY_ALLOC", "USETMAXREG.DEALLOC[S=2]",
        ),
        "class2_bbbp": ("UMOV", "DADD", "DFMA", "DSETP", "NOP", "DEPBAR", "BRA_uncond"),
        "class3_bbbb": ("MEMBAR.SC.CTA", "MEMBAR.SC.GPU", "MEMBAR.SC.SYS", "MEMBAR.ALL.CTA"),
        "y0_rfc_flush_total_pj": 303.31,
        "y0_rfc_flush_rf_sram_pj_range": (73.36, 111.40),
        "y0_rfc_flush_rf_sram_share_range": (0.25, 0.37),
        "y0_rfc_flush_serial_share_range": (0.63, 0.75),
        "tile_every8_ffma_time_pct": 19.49,
        "tile_every8_ffma_power_w": -42.4,
        "tile_every8_ffma_energy_tax_pct": 8.77,
        "start_skew_energy_null_pct": 0.49,
        "bar_exempt_clobber_rate": 1.0,
        "bar_arv_exempt_clobber_law": "exact N - 1 non-completing warps",
        "syncs_arrive_exempt_disjoint": True,
        "dual_exempt_async_proxy_stale_rate": 1.0,
        "nanosleep_syncs_embag_power_save_w": -16.1,
        "nanosleep_syncs_closes_exempt_edge_pct": 89.0,
        "balanced_tcgen05_gemm_exempt_time_pct": (0.18, 0.26),
        "nvcc133_ws_gemm_priority_gain_pct": (-0.14, -0.13),
    },
    "sm120": {
        "provenance": "explorer_only_sm120",
        "class0_pppp": (
            "HMMA", "OMMA.SF", "UFFMA", "UFADD", "UFMUL", "UFHADD", "UFHFMA",
            "UF2FP", "CS2UR", "CS2R", "UIADD3", "ULOP3", "USEL", "ULEA",
        ),
        "class1_bbpp": (
            "S2UR", "UTMALDG", "UTMASTG", "SYNCS", "NANOSLEEP.SYNCS",
            "USETMAXREG.TRY_ALLOC", "USETMAXREG.DEALLOC[S=2]", "BAR.ARV",
            "BAR.RED", "FENCE.VIEW.ASYNC.S", "@P BRA",
        ),
        "class2_bbbp": ("UMOV", "DADD", "DFMA", "DSETP", "NOP", "DEPBAR", "BRA_uncond"),
        "class3_bbbb": ("MEMBAR.SC.CTA", "MEMBAR.SC.GPU", "MEMBAR.SC.SYS", "MEMBAR.ALL.CTA"),
        "y0_rfc_flush_total_pj": 230.39,
        "y0_rfc_flush_rf_sram_pj_range": (63.02, 89.50),
        "y0_rfc_flush_rf_sram_share_range": (0.27, 0.39),
        "y0_rfc_flush_serial_share_range": (0.61, 0.73),
        "tdp400w_tile_clock_boost_mhz": 234.4,
        "tdp400w_tile_time_pct": 8.45,
        "tdp400w_tile_energy_tax_pct": 8.74,
        "mbar_sleep_w32_livelock_rescue_pct": (-32.91, -52.72),
        "mbar_sleep_iso192_power_save_w": -18.48,
    },
}

# RD14 (Wave 10: Front LL) Certified Integer/Uniform Sub-Pipe, Carry, Entropy, .reuse & TMU Laws
INT_SUBPIPE_PHYSICS: dict[str, dict[str, Any]] = {
    "b300": {
        "provenance": "blind_certified_b300",
        "p0_carry_iadd3_to_iadd3_x_floor": 4,
        "p0_carry_iadd3_to_imad_x_floor": 5,
        "imad_wide_bypass_cy": {"rd_to_rc": 4.235, "rd_lo_to_ra": 7.142, "rd_hi_to_ra": 9.142},
        "imad_wide_rd_hi_min_stall": 4,
        "imad_hi_even_rc_required": True,
        "imad_wide_fused_tput_gain_vs_ptx_pct": 27.2,
        "imad_wide_fused_pj_dyn_vs_ptx_pct": -38.85,
        "pj_dyn": {
            "IADD3": 375.4,
            "IADD3_X": 384.7,
            "PRMT_IMM": 298.2,
            "PRMT_DYN": 387.9,
            "PRMT_DYN_DELTA_EEO": 87.65,
            "BMSK": 217.9,
            "BMSK_W": 275.3,
            "BMSK_W_DELTA": 58.85,
            "IDP_4A_U8": 394.27,
            "IDP_4A_S8": 396.64,
            "IMAD_WIDE_RZ": 527.5,
            "IMAD_WIDE_RC": 690.8,
            "IMAD_WIDE_RC_DELTA": 179.89,
            "IMAD_HI_RZ": 491.5,
            "IMAD_HI_RC": 670.6,
            "IMAD_HI_RC_DELTA": 173.10,
            "POPC": 142.6,
            "FLO": 104.2,
            "BREV": 216.2,
            "UPOPC": 2.53,
            "UFLO": 3.13,
            "UBREV": 9.33,
            "UIMAD_WIDE": 14.57,
        },
        "sfu_bitops_lat_cy": 18.001,
        "sfu_bitops_tput_per_cy_smsp": 0.125,
        "udp_bitops_lat_cy": 4.25,
        "udp_bitops_tput_per_cy_smsp": 0.481,
        "udp_vs_sfu_tput_x": 3.85,
        "udp_vs_sfu_pj_dyn_win_x_range": (23.2, 56.4),
        "entropy_data_switch_frac_range": (0.627, 0.908),
        "eeo_reuse_1hit_pj_dyn": -25.52,
        "eeo_reuse_2hit_pj_dyn_range": (-70.79, -69.41),
        "eeo_reuse_pj_per_lane_range": (0.80, 1.11),
        "unified_sb_first_n_safe_limit": 53,
        "unified_sb_last_n_hard_limit": 54,
        "tmu_l2_promo_bytes": 128,
        "sust_vs_stg_l2_148sm_gain_pct_range": (19.5, 34.5),
        "sust_vs_stg_na_l2_pj_b_pct": -11.35,
        "cctl_ivall_wipes_only_ldg_l1": True,
    },
    "sm120": {
        "provenance": "explorer_only_sm120",
        "p0_carry_iadd_to_iadd_x_or_iadd3_x_floor": 5,
        "p0_carry_iadd_to_imad_x_floor": 4,
        "p0_carry_iadd3_to_iadd3_x_floor": 4,
        "imad_wide_bypass_cy": {"rd_to_rc": 4.24, "rd_lo_to_ra": 7.14, "rd_hi_to_ra": 9.14},
        "imad_wide_rd_hi_min_stall": 4,
        "imad_hi_even_rc_required": True,
        "pj_dyn": {
            "IADD": 325.2,
            "IADD_64": 561.2,
            "IADD3": 385.9,
            "PRMT_DYN_DELTA": 66.8,
            "BMSK_W_DELTA": 52.1,
            "IMAD_WIDE_RC_DELTA": 153.0,
            "IMAD_HI_RC_DELTA": 180.7,
            "POPC": 111.2,
            "FLO": 85.9,
            "BREV": 178.9,
            "UPOPC": 31.8,
            "UFLO": 31.2,
            "UBREV": 36.1,
            "UIADD3_64": 37.7,
            "UIMAD_WIDE": 44.9,
        },
        "udp_bitops_tput_per_cy_smsp": 0.955,
        "udp_vs_sfu_tput_x": 7.64,
        "ptxas_13286_udp_s01_y1_starves_sfu": True,
        "entropy_data_switch_frac_range": (0.600, 0.721),
        "eeo_reuse_1hit_pj_dyn": -26.5,
        "eeo_reuse_2hit_pj_dyn_range": (-95.98, -79.98),
        "eeo_reuse_pj_per_lane_range": (1.25, 1.50),
        "unified_sb_first_n_safe_limit": 53,
        "unified_sb_last_n_hard_limit": 54,
        "tmu_l2_promo_bytes": 32,
        "cctl_ivall_wipes_only_ldg_l1": True,
    },
}

# RD14 (Wave 10: Front MM) Certified Unpadded `DFMA` & Red-Team-Corrected `.FTZ` / Special-Value Physics
DFMA_PHYSICS: dict[str, dict[str, Any]] = {
    "b300": {
        "provenance": "blind_certified_b300",
        "unpadded_lat_cy": 54.008,
        "padded_ptxas_lat_cy": 63.848,
        "c_port_equals_a_port": True,
        "sm_wide_shared_pipe": True,
        "tput_cy_per_wo": 16.000,
        "unpadded_ilp8_w1_speedup_x": 2.72,
        "unpadded_ilp8_w2_speedup_x": 1.97,
        "dfma_to_ffma_pj_dyn_x": 5.57,
        "dfma_norm50_pj_dyn": 2103.8,
        "ffma_norm50_pj_dyn": 377.9,
        "rounding_mode_overhead_null": True,
        "ffma_sat_pure_gate_pct": -0.21,
        "fp16x2_sat_pure_gate_pct": -0.43,
        "bf16x2_relu_pure_gate_pct": 1.12,
        "bf16x2_relu_pure_gate_pj": 3.83,
        "ffma_ftz_sub_in_pct": -37.07,
        "ffma_ftz_sub_in_pj": -125.15,
        "ffma_ftz_sub_out_pct": -14.05,
        "ffma_ftz_sub_out_pj": -39.93,
        "ffma_ftz_zero_ac_rf_bus_pj": 26.46,
        "ffma_ftz_zero_ac_mul24_pj": 31.85,
        "fp16x2_ftz_sub_in_pct": -36.48,
        "fp16x2_ftz_sub_out_pct": -11.53,
        "dfma_sub_in_pct": -4.11,
        "ffma_sub_in_pct": -10.66,
        "ffma_fltmax_over_inf_pct": 1.81,
        "ffma_fltmax_over_inf_pj": 4.39,
        "bf16x2_vs_fp16x2_norm50_pct": -4.76,
        "dfma_ovf_pct": -20.73,
    },
    "sm120": {
        "provenance": "clean_room_gpu6_sm120",
        "unpadded_lat_cy": 55.011,
        "padded_ptxas_lat_cy": 63.976,
        "tput_cy_per_wo": 16.002,
        "rounding_mode_overhead_null": True,
        "ffma_sat_pure_gate_null": True,
        "ffma_ftz_sub_in_pct": -34.64,
        "ffma_ftz_sub_in_no_ovf_pct": -41.87,
        "ffma_ftz_sub_out_pct": -17.30,
        "fp16x2_ftz_sub_in_pct": -30.69,
        "fp16x2_ftz_sub_out_pct": -15.03,
        "bf16x2_vs_fp16x2_norm50_pct": -6.78,
        "dfma_norm50_pj_tot": 8584.3,
        "dfma_norm50_pj_dyn_explorer_only": 2890.0,
        "dfma_norm50_pj_dyn_provenance": "explorer_only_sm120",
    },
}

# RD14 (Wave 10: Front MM + GPU 6 threeway_audit.log) Blackwell Gen-2 FP4 MMA Law
# Refutes MM-S1's B300-divergence claim: live SM120 OMMA.SF == live B300 UTCOMMA != B200 (0 / 38,426 diffs!)
FP4_MMA_GEN2_LAW: dict[str, Any] = {
    "law_name": "Blackwell Gen-2 FP4 MMA Law (SM120 == B300 != B200)",
    "alignment_formula": "q = max(S, raw_exp(C)) - 35",
    "merge_group_k": 16,
    "max_physical_r_minus_s": 12,
    "min_accumulator_span_bits": 48,
    "subnormal_c_raw_exp": -126,
    "per_k16_subnormal_floor_exp": -174,
    "sm120_equals_b300": True,
    "b200_diverges_from_gen2": True,
    "sm120_vs_b300_live_diffs": 0,
    "sm120_vs_b300_live_vectors": 38426,
    "identical_divergences_vs_b200": 206,
    "b300": {
        "provenance": "blind_certified_b300",
        "opcode": "UTCOMMA",
        "formats": ("mxf4_2x", "mxf4_k96", "nvfp4_4x"),
        "cta_group_2_equals_1": True,
        "cta_group_2_verified_words": 250839040,
        "utcomma_54k_gen2_diffs": 0,
    },
    "sm120": {
        "provenance": "clean_room_gpu6_sm120",
        "opcode": "OMMA.SF",
        "determinism_188sm_diffs": 0,
        "determinism_188sm_checks": 15400960,
        "qmma_e2m1_unmasked_bits10_quirk": "E2M3(byte & 0x3F)",
    },
}

# Exact hardware MUFU.EX2 early-out comparator on BOTH SM120 & B300 (RedTeam-P #5)
MUFU_EX2_EARLY_OUT_EXP: int = 0x86
MUFU_EX2_EARLY_OUT_ABS_X: float = 128.0

# Shadow-compute TDP-theft multiplier on SM120 (BWM #027)
SM120_SHADOW_THEFT_WEIGHT: dict[str, float] = {
    "MUFU": 1.60,
    "FFMA": 1.35,
    "IMAD": 1.25,
    "IADD3": 0.95,
    "LDS": 0.90,
    "STS": 0.95,
    "LDG": 1.40,
    "STG": 1.50,
    "UDP": 0.08,
}

SM120_MAX_REGS_PER_SM = 65536
SM120_MAX_WARPS_PER_SM = 48
SM120_MAX_CTAS_PER_SM = 32
SM120_MAX_SMEM_PER_SM = 100 * 1024
SM120_REG_GRANULE = 8
SM120_SHADOW_REGS = 2  # BUG-040: SM120 reserves +2 shadow registers above max GPR index

B300_MAX_WARPS_PER_SM = 64
B300_MAX_SMEM_PER_SM = 228 * 1024

_UDP_64B_SRC_PAIR_OPS = frozenset({"UMOV", "USEL", "UIADD3", "UISETP", "UIMNMX"})
_NO_DEST_OPS = frozenset({
    "STG", "STS", "ST", "STL", "STSM", "STTM", "STAS", "UMEMSETS", "RED", "REDG", "LDGSTS",
    "BRA", "BRX", "BRXU", "JMP", "CALL", "RET", "EXIT", "NOP", "BAR",
    "BSSY", "BSYNC", "WARPSYNC", "DEPBAR", "MEMBAR", "ERRBAR", "FENCE",
    "NANOSLEEP", "SETMAXREG", "USETMAXREG", "UTMALDG", "UTMASTG", "UTMAPF",
    "UBLKCP", "UBLKPF", "UBLKRED", "UTCCP", "UTCSHIFT", "UTCBAR", "UCGABAR_ARV", "UCGABAR_WAIT",
    "ISETP", "FSETP", "DSETP", "HSETP2", "UISETP", "UFSETP", "PLOP3", "UPLOP3",
})
_RAW_HEX_RE = re.compile(r"^__raw__0x([0-9a-fA-F]{32})$", re.IGNORECASE)
_REG_TOKEN_RE = re.compile(r"\bR(\d+)(\.reuse)?\b")
_UREG_TOKEN_RE = re.compile(r"\bUR(\d+)(\.reuse)?\b")


def should_transpose_b300_tc(row_sparsity: float, elem_sparsity: float = 0.0) -> bool:
    """RedTeam-P certified C^T = B^T A^T transpose gate for B300 tcgen05 (A-stationary / B-streaming)."""
    r = max(0.0, min(1.0, float(row_sparsity)))
    e = max(0.0, min(1.0, float(elem_sparsity)))
    if r >= 0.25:
        return True
    if e > 0.60:
        return True
    return False


def _norm_arch_key(arch: str) -> str:
    a = arch.lower()
    return "b300" if ("103" in a or "100" in a or "b300" in a) else "sm120"


def classify_pipe(base_op: str) -> str:
    b = base_op.upper()
    if b in PIPE_TC:
        return "TC"
    if b in PIPE_UDP:
        return "UDP"
    if b in PIPE_CLASS_S:
        return "CLASS_S"
    if b in PIPE_PORT_B:
        return "PORT_B"
    if b in PIPE_LSU:
        return "LSU"
    if b in PIPE_XU:
        return "XU"
    if b in PIPE_CLASS_A:
        return "CLASS_A"
    if b in PIPE_CTRL:
        return "CTRL"
    return "OTHER"


# ---------------------------------------------------------------------------
# Lightweight Normalized Instruction View over sasskit.ir.model.SassInsn
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PhysInsnView:
    """Normalized physics-extractor view over ``SassInsn`` (handles opaque B300 LDG.E.NA.128)."""

    idx: int
    label: str | None
    wait_mask: str
    rbar: str
    wbar: str
    yield_flag: bool
    stall: int
    pred_guard: str | None
    opcode_full: str
    base_op: str
    operands_text: str
    dst_regs: tuple[int, ...]
    src_regs: tuple[tuple[int, bool], ...]  # port-ordered (reg, has_reuse), duplicates preserved
    dst_uregs: tuple[int, ...]
    src_uregs: tuple[int, ...]


def _decode_raw_ldg_na_128_insn(ins: SassInsn) -> _PhysInsnView | None:
    """Decode B300 bare ``LDG.E.NA.128`` opaque ``__raw__0x...0c5e1d00...0981`` word (RD9 Front V)."""
    m = _RAW_HEX_RE.match(ins.opcode_full.strip())
    if not m:
        return None
    word = int(m.group(1), 16)
    lo = word & ((1 << 64) - 1)
    hi = word >> 64
    if (lo & 0xFFF) != 0x981 or (hi & 0xFFFFFFFF) != 0x0C5E1D00:
        return None
    pg = (lo >> 12) & 0xF
    rd = (lo >> 16) & 0xFF
    ra = (lo >> 24) & 0xFF
    ur = (lo >> 32) & 0xFF
    imm = (lo >> 40) & 0xFFFFFF
    if imm & 0x800000:
        imm -= 0x1000000
    stall = max(1, (hi >> 41) & 0xF)
    yflag = bool((hi >> 45) & 1)
    wbar_n = (hi >> 46) & 0x7
    rbar_n = (hi >> 49) & 0x7
    bmask = (hi >> 52) & 0x3F
    wait_mask = "".join(str(b) if ((bmask >> b) & 1) else "-" for b in range(6))
    wbar = str(wbar_n) if wbar_n < 6 else "-"
    rbar = str(rbar_n) if rbar_n < 6 else "-"
    imm_str = f"+0x{imm:x}" if imm > 0 else (f"-0x{-imm:x}" if imm < 0 else "")
    pred_guard = None if pg == 0x7 else f"@{'!' if (pg & 8) else ''}P{pg & 7}"
    rd_tok = "RZ" if rd == 255 else f"R{rd}"
    ra_tok = "RZ" if ra == 255 else f"R{ra}"
    ur_tok = "URZ" if ur >= 64 else f"UR{ur}"
    operands_text = f"{rd_tok}, desc[{ur_tok}][{ra_tok}.64{imm_str}]"
    dst_regs = tuple(range(rd, min(255, rd + 4))) if rd != 255 else ()
    src_regs = ((ra, False),) if ra != 255 else ()
    src_uregs = (ur,) if ur < 64 else ()
    return _PhysInsnView(
        idx=ins.idx,
        label=ins.label_before[-1] if ins.label_before else None,
        wait_mask=wait_mask,
        rbar=rbar,
        wbar=wbar,
        yield_flag=yflag,
        stall=stall,
        pred_guard=pred_guard,
        opcode_full="LDG.E.NA.128",
        base_op="LDG",
        operands_text=operands_text,
        dst_regs=dst_regs,
        src_regs=src_regs,
        dst_uregs=(),
        src_uregs=src_uregs,
    )


def _reg_width_for_op(opcode_full: str, base_op: str, op_idx: int) -> int:
    up = opcode_full.upper()
    b = base_op.upper()
    if b in ("HMMA", "QMMA", "OMMA", "IMMA"):
        if op_idx in (0, 1, 3):
            return 4
        if op_idx == 2:
            return 2
    if b == "DMMA":
        return 2
    if ".128" in up or (b == "LDSM" and ".4" in up):
        return 4
    if ".64" in up or ".WIDE" in up or b == "CS2R":
        if b == "IMAD" and ".WIDE" in up:
            return 2 if op_idx in (0, 3) else 1
        return 2
    if b in ("FFMA2", "FADD2", "FMUL2"):
        return 2
    return 1


def _to_phys_view(ins: SassInsn) -> _PhysInsnView:
    """Convert a ``sasskit.ir.model.SassInsn`` to a port-ordered physics view."""
    if ins.opcode_full.lower().startswith("__raw__0x"):
        decoded = _decode_raw_ldg_na_128_insn(ins)
        if decoded is not None:
            return decoded

    ctrl: ControlWord | None = ins.ctrl
    if ctrl is not None:
        wait_mask = "".join(str(b) if (ctrl.wait_mask & (1 << b)) else "-" for b in range(6))
        rbar = "-" if ctrl.read_bar is None else str(ctrl.read_bar)
        wbar = "-" if ctrl.write_bar is None else str(ctrl.write_bar)
        yflag = ctrl.yield_flag
        stall = ctrl.stall
    else:
        wait_mask, rbar, wbar, yflag, stall = "------", "-", "-", False, 1

    base_op = ins.base_op.upper()
    opcode_full = ins.opcode_full
    op_tokens = ins.operands
    operands_text = ", ".join(op_tokens)

    dst_regs: list[int] = []
    src_regs: list[tuple[int, bool]] = []
    dst_uregs: list[int] = []
    src_uregs: list[int] = []

    has_dst = base_op not in _NO_DEST_OPS
    dst_consumed = False
    reg_op_pos = 0
    for tok_idx, tok in enumerate(op_tokens):
        if re.fullmatch(r"!?(?:UP|P)(?:T|\d+)", tok):
            continue
        if "[" in tok:
            tok_low = tok.lower()
            is_gdesc = tok_low.startswith("gdesc[")
            is_bscale_tmem = (
                base_op in TCGEN05_OPS
                and tok_low.startswith("tmem[")
                and tok_idx == 5
                and len(op_tokens) >= 7
            )
            for um in _UREG_TOKEN_RE.finditer(tok):
                u = int(um.group(1))
                if u < 64:
                    src_uregs.append(u)
                    if (is_gdesc or is_bscale_tmem) and (u + 1) < 64:
                        src_uregs.append(u + 1)
            for rm in _REG_TOKEN_RE.finditer(tok):
                r = int(rm.group(1))
                if r != 255:
                    src_regs.append((r, bool(rm.group(2))))
            continue

        rm = _REG_TOKEN_RE.search(tok)
        um = _UREG_TOKEN_RE.search(tok)
        if rm:
            r = int(rm.group(1))
            is_reuse = bool(rm.group(2))
            w = _reg_width_for_op(opcode_full, base_op, reg_op_pos)
            if has_dst and not dst_consumed:
                dst_consumed = True
                if r != 255:
                    dst_regs.extend(range(r, min(255, r + w)))
            else:
                if r != 255:
                    src_regs.append((r, is_reuse))
            reg_op_pos += 1
        elif um:
            u = int(um.group(1))
            if has_dst and not dst_consumed and (
                base_op.startswith("U") or base_op in ("R2UR", "S2UR", "CS2UR", "LDCU")
            ):
                dst_consumed = True
                if u < 64:
                    up_op = opcode_full.upper()
                    uw = (
                        4
                        if ".128" in up_op
                        else (
                            2
                            if any(m in up_op for m in (".64", ".U64", ".S64", ".WIDE"))
                            else 1
                        )
                    )
                    dst_uregs.extend(range(u, min(64, u + uw)))
            else:
                if u < 64:
                    src_uregs.append(u)
            reg_op_pos += 1

    return _PhysInsnView(
        idx=ins.idx,
        label=ins.label_before[-1] if ins.label_before else None,
        wait_mask=wait_mask,
        rbar=rbar,
        wbar=wbar,
        yield_flag=yflag,
        stall=stall,
        pred_guard=ins.guard,
        opcode_full=opcode_full,
        base_op=base_op,
        operands_text=operands_text,
        dst_regs=tuple(dst_regs),
        src_regs=tuple(src_regs),
        dst_uregs=tuple(dst_uregs),
        src_uregs=tuple(src_uregs),
    )


def urf_quad_cost(ins: Any) -> tuple[int, int]:
    """Return ``(r_128_quads, r_64_pairs)`` for a UDP instruction (BWM #024 & cr19 N-URF1).

    Accepts either a ``SassInsn``, a ``_PhysInsnView``, or any ParsedInsn-compatible object.
    """
    if isinstance(ins, SassInsn):
        ins = _to_phys_view(ins)
    if not ins.src_uregs:
        return (1, 1)
    b = ins.base_op.upper()
    mods = {f".{m}" for m in ins.opcode_full.upper().split(".")[1:]}
    has_64 = bool(mods & {".64", ".U64", ".S64"})
    src_pair_op = has_64 and b in _UDP_64B_SRC_PAIR_OPS
    is_wide_mul = b == "UIMAD" and ".WIDE" in mods
    wide_addend_ur: int | None = None
    if is_wide_mul and ins.operands_text:
        toks = [t.strip() for t in ins.operands_text.split(",") if t.strip()]
        for tok in reversed(toks[1:]):
            if re.fullmatch(r"!?(?:UP|P)(?:T|\d+)", tok, re.IGNORECASE):
                continue
            m_add = re.search(r"\bUR(\d+)\b", tok)
            if m_add:
                u_add = int(m_add.group(1))
                if 0 <= u_add < 64:
                    wide_addend_ur = u_add
            break

    expanded: list[int] = []
    for u in ins.src_uregs:
        if not (0 <= u < 64):
            continue
        expanded.append(u)
        if src_pair_op or (wide_addend_ur is not None and u == wide_addend_ur):
            if u + 1 < 64:
                expanded.append(u + 1)

    if not expanded:
        return (1, 1)
    q128 = len({u >> 2 for u in expanded})
    p64 = len({u >> 1 for u in expanded})
    return (max(1, q128), max(1, p64))


def urf_quad_issue_cycles(ins: Any, *, arch: str = "sm120") -> int:
    """Exact RD10 128-bit Aligned-Quad URF issue cycles: ``T_SM120 = max(1, #q)``, ``T_B300 = max(2, #q)``, ``UMOV = 1c``."""
    if isinstance(ins, SassInsn):
        ins = _to_phys_view(ins)
    q128, _p64 = urf_quad_cost(ins)
    akey = _norm_arch_key(arch)
    if ins.base_op.upper() == "UMOV":
        return 1
    if akey == "b300":
        return max(2, q128)
    return max(1, q128)


def smem_bank_pj_dyn_per_byte(op: str, k_banks: float, *, arch: str = "sm120") -> float:
    """RD12 active SRAM bank clock-gating linear model (pJ_dyn/B) for ``LDS.32`` & ``LDS.128``."""
    akey = _norm_arch_key(arch)
    tbl = SMEM_BANK_CLOCK_GATING[akey]
    op_u = op.upper()
    k = max(1.0, float(k_banks))
    if "128" in op_u:
        a, b = tbl["lds128_linear_pj_b"]
        return a + b * k
    a, b = tbl["lds32_linear_pj_b"]
    return a + b * k


def match_any_latency_cycles(unique_vals: int, *, arch: str = "sm120", is_u64: bool = False) -> float:
    """RD10 closed-form ``MATCH.ANY(U)`` latency (cycles) for ``U in 1..32`` unique values/warp."""
    akey = _norm_arch_key(arch)
    u = max(1, min(32, int(unique_vals)))
    base = 27.38 if akey == "b300" else 17.75
    slope = 13.0 if is_u64 else 11.0
    return base + slope * u


_PER_LANE_SR_RE = re.compile(
    r"\b(?:SR_TID(?:\.[XYZ])?|SR_LANEID|SR_VIRTID|SR_LANEMASK_(?:EQ|LE|LT|GE|GT))\b",
    re.IGNORECASE,
)


def bar_sync_latency_cycles(warps: int, *, arch: str = "sm120", reg_count: bool = False) -> float:
    """RD13 closed-form `BAR.SYNC(W)` latency: `12.16 + 2*W` (SM120) / `12.66 + 2*W` imm (`24.7 + 2*W` reg, B300)."""
    akey = _norm_arch_key(arch)
    w = max(1, int(warps))
    if akey == "b300":
        base = 24.70 if reg_count else 12.66
    else:
        base = 12.16
    return base + 2.0 * float(w)


def bar_red_popc_staircase_tier(warps: int) -> int:
    """Discrete 4-warp SMSP-occupancy staircase tier `ceil(W/4)` for `BAR.RED.POPC` (RD13 JJ-6, II-10)."""
    return (max(1, int(warps)) + 3) // 4


def bar_red_popc_latency_cycles(warps: int, *, arch: str = "sm120") -> float:
    """RD13 piecewise `BAR.RED.POPC(W)` latency with exact discrete 4-warp SMSP staircase jumps."""
    akey = _norm_arch_key(arch)
    w = max(1, min(32, int(warps)))
    # Base measured at W=4: 46.73c (SM120), 45.60c (B300); +2.0c/W inside each 4-warp tier + discrete tier jumps
    base_0 = 37.60 if akey == "b300" else 38.73
    jumps = BARRIER_PHYSICS[akey]["bar_red_popc_tier_jumps_cy"]
    extra = sum(float(j) for thresh, j in jumps.items() if w >= int(thresh))
    return base_0 + 2.0 * float(w) + extra


def usetmaxreg_round_granule(regs: int) -> int:
    """RD13 exact 8-register hardware granule on BOTH `DEALLOC` and non-mult-8 `TRY_ALLOC`."""
    return ((max(1, int(regs)) + 7) // 8) * 8


def usetmaxreg_inc_latency_cycles(delta_regs: int, *, arch: str = "sm120") -> float:
    """RD13 exact `USETMAXREG.TRY_ALLOC` net latency: `37 + ceil(Delta/32)` (SM120) / `22 + ceil(Delta/32)` (B300)."""
    akey = _norm_arch_key(arch)
    base = 22.0 if akey == "b300" else 37.0
    d = max(0, int(delta_regs))
    return base + (0.0 if d == 0 else float((d + 31) // 32))


def usetmaxreg_dec_latency_cycles(*, arch: str = "sm120") -> float:
    """RD13 constant `USETMAXREG.DEALLOC` net latency: `60.0c` (SM120) / `53.0c` (B300)."""
    return 53.0 if _norm_arch_key(arch) == "b300" else 60.0


def tma_g2s_port_b_per_cy(box_width_bytes: int, *, arch: str = "sm120") -> float:
    """RD13 unified 1-SM TMA G2S port ceiling: `1 row/cy * min(box_w, 128 B)` (B300, 125.9 B/cy) vs `min(box_w, 32 B)` (SM120, 31.8 B/cy)."""
    akey = _norm_arch_key(arch)
    bw = max(1, int(box_width_bytes))
    if akey == "b300":
        return float(min(bw, 128)) * (125.9 / 128.0)
    return float(min(bw, 32)) * (31.8 / 32.0)


def tile_quantized_stall_cycles(stall: int) -> float:
    """RD14 KK-5 / KK-S4 exact `TILE (010, Y=0)` `W=1` stall quantizer: `4 * ceil(S / 4) + 0.44`."""
    s = max(1, int(stall))
    return float(4 * ((s + 3) // 4)) + 0.44


def fp4_mma_gen2_trunc_exp(s_max_exp: int, c_raw_exp: int) -> int:
    """RD14 MM-3 / GPU 6 Blackwell Gen-2 FP4 MMA Law (`SM120 == B300 != B200`): `q = max(S, raw_exp(C)) - 35`."""
    return max(int(s_max_exp), int(c_raw_exp)) - 35


def max_active_clusters(cluster_size: int, ctas_per_sm: int = 1, *, arch: str = "sm120") -> int:
    """Exact RD10 closed-form cluster capacity ``sum_{N_g >= C} floor(B * N_g / C)`` across SM120 / B300 domains."""
    akey = _norm_arch_key(arch)
    c = max(1, int(cluster_size))
    b = max(1, int(ctas_per_sm))
    if akey == "sm120":
        b = min(b, int(CLUSTER_DOMAINS["sm120"]["cluster_ctas_per_sm_cap"]))
    domains = CLUSTER_DOMAINS[akey]["domains"]
    return sum((b * ng) // c for ng in domains if ng >= c)


def estimate_insn_pj_dyn(
    ins: Any,
    *,
    arch: str = "sm120",
    dram_miss_rate: float = 0.0,
    reuse_hits: int = 0,
    extra_bank_cy: float = 0.0,
    delta_xor: float = 0.50,
    active_lane_frac: float = 1.0,
    has_enl2_desc: bool = False,
) -> float:
    """RD8-RD12 calibrated sub-instruction dynamic energy (pJ/warp-op, standardized at delta_XOR=0.50)."""
    if isinstance(ins, SassInsn):
        ins = _to_phys_view(ins)
    akey = _norm_arch_key(arch)
    tbl = SM120_PJ_DYN_WARP if akey == "sm120" else B300_PJ_DYN_WARP
    phy = SUBINSN_PHYSICS[akey]
    b = ins.base_op.upper()
    up = ins.opcode_full.upper()

    if b == "CS2UR":
        if akey == "sm120":
            e = float(tbl["CS2UR_32" if ".32" in up else "CS2UR_64"])
        else:
            e = float(tbl["UDP"])
    elif b == "CS2R":
        e = float(tbl["CS2R_32" if ".32" in up else "CS2R_64"])
    elif b == "S2UR":
        e = float(tbl["S2UR"])
    elif b == "S2R":
        ops_u = ins.operands_text.upper()
        if _PER_LANE_SR_RE.search(ops_u):
            if akey == "sm120":
                e = float(tbl["S2R_TIDX" if "SR_TID" in ops_u else "S2R_LANEID"])
            else:
                e = float(tbl["S2R_LANE"])
        else:
            e = float(tbl["S2R_UNI"])
    elif b == "BAR":
        e = float(tbl["BAR_RED_POPC"] if ".POPC" in up else tbl["BAR_SYNC"])
    elif b == "SYNCS":
        e = float(tbl["MBAR"])
    elif b in PIPE_UDP:
        if b == "UIMAD" and ".WIDE" in up and "UIMAD_WIDE" in tbl:
            e = float(tbl["UIMAD_WIDE"])
        elif b == "UIADD3" and ".64" in up and "UIADD3_64" in tbl:
            e = float(tbl["UIADD3_64"])
        elif b in tbl:
            e = float(tbl[b])
        else:
            e = float(tbl["LDCU"] if b == "LDCU" else tbl["UDP"])
    elif b in ("LDS", "STS", "LDSM", "STSM"):
        base_k = "STS" if b == "STSM" else b
        w = 128 if (".128" in up or ".4" in up or ".X4" in up) else (64 if (".64" in up or ".2" in up or ".X2" in up) else 32)
        e = float(tbl[base_k]) * WIDTH_MULT[(akey, base_k)][w]
    elif b in ("LDL", "STL"):
        w = 128 if ".128" in up else (64 if ".64" in up else 32)
        w_scale = 1.0 if w == 128 else (0.52 if w == 64 else 0.30)
        e = float(tbl[b]) * w_scale
    elif b == "ATOMS":
        if ".POPC" in up:
            e = float(tbl["ATOMS_POPC"])
        elif ".CAST" in up and ".SPIN" in up:
            e = float(tbl["ATOMS_CAST_SPIN"])
        else:
            e = float(tbl["ATOMS"])
    elif b == "BRA":
        if akey == "b300" and ins.stall < 4:
            e = float(phy["bra_tk_s01_pj"])
        else:
            e = float(tbl["BRA"])
    elif b in ("LDG", "STG"):
        w = 256 if ".256" in up else (128 if ".128" in up else (64 if ".64" in up else 32))
        eff_miss = max(0.0, min(1.0, dram_miss_rate))
        if b == "LDG" and akey == "b300":
            if ".NA" in up and not has_enl2_desc:
                eff_miss = max(eff_miss, 0.94)
            elif ".EF" in up or ".CS" in up:
                eff_miss = max(eff_miss, 0.55)
        if b == "STG" and akey == "sm120" and (".EF" in up or ".CS" in up):
            eff_miss = max(eff_miss, 0.65)
        e_l2 = float(tbl[f"{b}_L2"]) * WIDTH_MULT[(akey, f"{b}_L2")][w]
        e_dr = float(tbl[f"{b}_DRAM"]) * WIDTH_MULT[(akey, f"{b}_DRAM")][w]
        e = (1.0 - eff_miss) * e_l2 + eff_miss * e_dr
    elif b == "LDGSTS":
        is_bypass = ".BYPASS" in up
        save_l2 = float(phy["ldgsts_rf_bypass_l2"]) * (1.0 if is_bypass else 0.5)
        save_dr = float(phy["ldgsts_rf_bypass_dram"]) * (1.0 if is_bypass else 0.5)
        e_l2 = max(1000.0, float(tbl["LDG_L2"]) + float(tbl["STS"]) - save_l2)
        e_dr = max(5000.0, float(tbl["LDG_DRAM"]) + float(tbl["STS"]) - save_dr)
        eff_miss = max(0.0, min(1.0, dram_miss_rate))
        e = (1.0 - eff_miss) * e_l2 + eff_miss * e_dr
    elif b in TCGEN05_OPS:
        if b == "UTCHMMA":
            e = float(B300_PJ_DYN_WARP["UTCHMMA_BF16"]) / 4.0
        elif b == "UTCQMMA":
            e = float(B300_PJ_DYN_WARP["UTCHMMA_FP8"]) / 4.0
        elif b == "UTCOMMA":
            is_mx96 = (".6X" in up) or ("MX" in up) or ("K96" in up)
            key = "UTCOMMA_MX96" if is_mx96 else "UTCOMMA_NVFP4"
            e = float(B300_PJ_DYN_WARP[key]) / 4.0
        else:
            e = float(B300_PJ_DYN_WARP["UTCHMMA_BF16"]) / 4.0
    else:
        e = float(tbl.get(b, 200.0))
        if b == "MUFU" and akey == "b300" and ".EX2" in up and ("BF16X2" in up or "F16X2" in up):
            # RD11 CC-B300-2c: B300 MUFU.EX2.BF16x2 cuts pJ_dyn/elem by -40.5%..-55.5%
            e *= 0.595
        elif b == "FFMA2" and akey == "b300":
            # RD11 CC-B300-3a: FFMA2_UR (-22.9%) vs 0%-.reuse 6-read-port wall (+54.5%)
            if ins.src_uregs:
                e *= 0.771
            elif len(ins.src_regs) >= 3 and not any(ru for _, ru in ins.src_regs[:3]):
                e *= 1.545
        if b == "LDC" and ".64" in up:
            e *= 1.32 if akey == "sm120" else 1.14
        elif b == "IMAD" and ".WIDE" in up:
            e *= float(phy["imad_wide_mult"])
        elif b == "MOV" and not ins.src_regs:
            e = max(20.0, e - float(phy["mov_imm_save_pj"]))
        elif b in ("FFMA", "FHFMA", "IADD3", "IMAD") and len(ins.src_regs) >= 3:
            e += float(phy["extra_3rd_read_pj"])
        if b in ("FFMA", "FHFMA", "FADD", "FMUL", "IADD3", "IMAD", "LEA", "LOP3", "SHF", "PRMT") and not ins.dst_regs:
            e = max(20.0, e - float(phy["rf_write_pj"]))
        if reuse_hits > 0:
            e = max(20.0, e - reuse_hits * float(phy["reuse_hit_save"]))
        if extra_bank_cy > 0.0:
            e += extra_bank_cy * float(phy["bank_conflict_cy_pj"])
        slope = phy["setd_slopes_per_dxor"].get(b)
        if slope is not None and abs(delta_xor - 0.50) > 1e-6:
            e = max(20.0, e + slope * (delta_xor - 0.50))

    # RD8 Front U C6-C7 two-tier affine predication gating
    if ins.pred_guard and active_lane_frac < 0.999:
        if active_lane_frac <= 0.0:
            e *= 0.03
        else:
            e *= 0.40 + 0.60 * max(0.0, min(1.0, active_lane_frac))
    return max(0.0, e)


def _estimate_rf_bank_model(insns: list[_PhysInsnView]) -> dict[str, float]:
    """Simulate Blackwell's 2-bank (R%2) scalar RF + 6-entry (Slot, Bank) RFC + RD11 exact 1.5c alternating law."""
    rfc: dict[tuple[int, int], int] = {}
    extra_bank_cycles = 0.0
    imad_wide_same_parity = 0
    reuse_hits = 0
    reuse_marks = 0
    rfc_flushes = 0
    rfc_live_flushes = 0
    prev_heavy_bank: int | None = None
    prev_extra_added: float = 0.0
    in_alt_run: bool = False
    opp_bank_overlaps = 0
    bank_run_len = 0
    max_bank_run = 0
    same_bank_3read_insns = 0

    for ins in insns:
        if ins.label is not None or ins.base_op in PIPE_CTRL:
            rfc.clear()
            prev_heavy_bank = None
            prev_extra_added = 0.0
            in_alt_run = False
            bank_run_len = 0

        bank_reads = [0, 0]
        is_wide_imad = ins.base_op == "IMAD" and ".WIDE" in ins.opcode_full.upper()
        seen_32: set[int] = set()
        for port, (r, has_reuse) in enumerate(ins.src_regs[:3]):
            if has_reuse:
                reuse_marks += 1
            slot = (port, r & 1)
            hit = rfc.get(slot) == r
            if hit:
                reuse_hits += 1
            else:
                if is_wide_imad and port == 2:
                    bank_reads[0] += 1
                    bank_reads[1] += 1
                elif r not in seen_32:
                    bank_reads[r & 1] += 1
                    seen_32.add(r)
            if has_reuse:
                rfc[slot] = r
            else:
                rfc.pop(slot, None)

        if is_wide_imad and len(ins.src_regs) >= 2:
            r0, _ = ins.src_regs[0]
            r1, _ = ins.src_regs[1]
            if r0 != r1 and (r0 & 1) == (r1 & 1) and not any(x[1] for x in ins.src_regs[:3]):
                imad_wide_same_parity += 1

        max_b = max(bank_reads[0], bank_reads[1])
        heavy_bank = 0 if bank_reads[0] > bank_reads[1] else (1 if bank_reads[1] > bank_reads[0] else None)
        if max_b >= 3:
            same_bank_3read_insns += 1
        if max_b > 1:
            extra = float(max_b - 1)
            if prev_heavy_bank is not None and heavy_bank is not None and heavy_bank != prev_heavy_bank:
                # RD11 BB-SM120/B300 exact pairwise alternating law:
                # (EEO)+(OOE) and (EEE)+(OOO) both average 1.50c/op (extra = 0.50c/op)!
                if not in_alt_run and prev_extra_added > 0.5:
                    extra_bank_cycles -= (prev_extra_added - 0.5)
                extra = 0.5
                in_alt_run = True
                opp_bank_overlaps += 1
                bank_run_len = 1
            elif heavy_bank is not None and heavy_bank == prev_heavy_bank:
                in_alt_run = False
                bank_run_len += 1
                max_bank_run = max(max_bank_run, bank_run_len)
            else:
                in_alt_run = False
                bank_run_len = 1
            extra_bank_cycles += extra
            prev_extra_added = extra
        else:
            in_alt_run = False
            prev_extra_added = 0.0
            bank_run_len = 0

        prev_heavy_bank = heavy_bank

        if not ins.yield_flag:
            # RD11 BB-SM120/B300: yield (bit 109=0) flushes (Slot, Bank) RFC unconditionally across S01..S05!
            if rfc:
                rfc_live_flushes += 1
            rfc.clear()
            rfc_flushes += 1

    n = max(1, len(insns))
    return {
        "c_rf_extra_bank_cy": extra_bank_cycles,
        "c_rf_extra_bank_cy_per_insn": extra_bank_cycles / n,
        "c_rf_3read_same_bank_frac": same_bank_3read_insns / n,
        "c_rf_opp_bank_overlaps": float(opp_bank_overlaps),
        "c_rf_max_bank_run": float(max_bank_run),
        "c_imad_wide_same_parity": float(imad_wide_same_parity),
        "t_reuse_marks": float(reuse_marks),
        "t_reuse_hits": float(reuse_hits),
        "t_reuse_hit_rate": reuse_hits / max(1, reuse_marks),
        "t_rfc_flushes_y0": float(rfc_flushes),
        "t_rfc_live_flushes_y0": float(rfc_live_flushes),
    }


def _extract_all_loop_bodies(insns: list[Any]) -> list[list[Any]]:
    """Extract all real inner loops (backward BRA target..BRA) excluding post-EXIT padding."""
    label_pos: dict[str, int] = {}
    for i, x in enumerate(insns):
        lbl = getattr(x, "label", None)
        if lbl:
            label_pos[lbl] = i
        else:
            lbs = getattr(x, "label_before", ())
            for lb in lbs:
                label_pos[lb] = i
    spans: list[tuple[int, int]] = []
    for i, x in enumerate(insns):
        if x.base_op == "BRA" and x.operands_text:
            tgt = x.operands_text.split(",")[-1].strip()
            if tgt in label_pos and label_pos[tgt] < i:
                s, e = label_pos[tgt], i + 1
                if (e - s) < 4:
                    continue
                if any(y.base_op in ("EXIT", "RET") and not y.pred_guard for y in insns[s:i]):
                    continue
                spans.append((s, e))
    if not spans:
        return [insns]
    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return [insns[s:e] for s, e in merged]


def _extract_loop_body(insns: list[Any]) -> list[Any]:
    loops = _extract_all_loop_bodies(insns)
    if len(loops) == 1:
        return loops[0]
    out: list[Any] = []
    for lp in loops:
        out.extend(lp)
    return out


@dataclass
class DataStats:
    """Set D — offline representative operand / switching statistics."""

    b_xor_toggle_density: float = 0.50
    b_hamming_mean: float = 0.50
    b_zero_frac: float = 0.0
    a_zero_frac: float = 0.0
    exp_toggle_rate: float = 0.35
    addr_repeat_rate: float = 0.25


@dataclass
class HistoryContext:
    """Set H — execution history, hardware state & graph neighborhood context."""

    prefix_power_w: float = 200.0
    prefix_duration_ms: float = 0.0
    governor_state_fast: float = 0.0
    governor_state_slow: float = 0.0
    temp_start_c: float = 35.0
    power_cap_w: float = 400.0
    suffix_is_tdp_capped: float = 0.0
    suffix_compute_intensity: float = 0.5
    regime_steady_state: float = 1.0
    active_warps_per_cta: float = 8.0
    ctas_per_sm: float = 2.0


def compute_sm120_occupancy(
    regcount: int,
    warps_per_cta: int,
    shared_bytes: int = 0,
) -> tuple[int, int, float]:
    """Compute exact SM120 occupancy ``(ctas_per_sm, active_warps_per_sm, occ_frac)``."""
    w = max(1, min(32, int(warps_per_cta)))
    rc_g = max(SM120_REG_GRANULE, ((max(1, int(regcount)) + SM120_REG_GRANULE - 1) // SM120_REG_GRANULE) * SM120_REG_GRANULE)
    max_ctas_warps = SM120_MAX_WARPS_PER_SM // w
    max_ctas_regs = SM120_MAX_REGS_PER_SM // (rc_g * 32 * w)
    max_ctas_smem = (SM120_MAX_SMEM_PER_SM // int(shared_bytes)) if int(shared_bytes) > 0 else SM120_MAX_CTAS_PER_SM
    ctas = max(1, min(SM120_MAX_CTAS_PER_SM, max_ctas_warps, max_ctas_regs, max_ctas_smem))
    active_warps = ctas * w
    return ctas, active_warps, active_warps / float(SM120_MAX_WARPS_PER_SM)


def compute_blackwell_occupancy(
    regcount: int,
    warps_per_cta: int,
    shared_bytes: int = 0,
    *,
    arch: str = "sm120",
    cluster_size: int = 1,
    has_cluster_attr: bool = False,
    tmem_cols: int = 0,
    relinquishes_tmem_permit: bool = False,
) -> tuple[int, int, float]:
    """Compute exact SM120 (48w, 100 KiB) or B300 sm_103a (64w, 228 KiB) occupancy.

    Incorporates certified RD10 cluster & TMEM laws:
    - SM120 (``X-SM120-1B``): setting ``clusterDim`` (even ``(1,1,1)``) caps residency at **2 CTAs/SM**.
    - B300 (``X-B300-X3``): ``tcgen05`` kernels holding ``tmem_cols > 0`` without
      ``relinquish_alloc_permit`` cap at **1 CTA/SM**; calling ``tcgen05.relinquish_alloc_permit``
      unlocks ``floor(512 / tmem_cols)`` up to **16 CTAs/SM** (non-cluster) or **8 CTAs/SM** (clustered).
    """
    akey = _norm_arch_key(arch)
    max_warps = B300_MAX_WARPS_PER_SM if akey == "b300" else SM120_MAX_WARPS_PER_SM
    max_smem = B300_MAX_SMEM_PER_SM if akey == "b300" else SM120_MAX_SMEM_PER_SM
    w = max(1, min(32, int(warps_per_cta)))
    rc_g = max(SM120_REG_GRANULE, ((max(1, int(regcount)) + SM120_REG_GRANULE - 1) // SM120_REG_GRANULE) * SM120_REG_GRANULE)
    max_ctas_warps = max_warps // w
    max_ctas_regs = SM120_MAX_REGS_PER_SM // (rc_g * 32 * w)
    max_ctas_smem = (max_smem // int(shared_bytes)) if int(shared_bytes) > 0 else SM120_MAX_CTAS_PER_SM
    ctas = max(1, min(SM120_MAX_CTAS_PER_SM, max_ctas_warps, max_ctas_regs, max_ctas_smem))

    is_clustered = bool(has_cluster_attr) or int(cluster_size) > 1
    if akey == "sm120" and is_clustered:
        ctas = min(ctas, int(CLUSTER_DOMAINS["sm120"]["cluster_ctas_per_sm_cap"]))
    elif akey == "b300" and int(tmem_cols) > 0:
        if relinquishes_tmem_permit:
            cap_tmem = (
                int(CLUSTER_DOMAINS["b300"]["relinquish_cluster_max_ctas"])
                if is_clustered
                else int(CLUSTER_DOMAINS["b300"]["relinquish_non_cluster_max_ctas"])
            )
            tmem_limit = max(1, min(cap_tmem, int(CLUSTER_DOMAINS["b300"]["tmem_cols_per_sm"]) // int(tmem_cols)))
            ctas = min(ctas, tmem_limit)
        else:
            ctas = 1

    active_warps = ctas * w
    return ctas, active_warps, active_warps / float(max_warps)


def extract_features(
    sass_text: str | KernelIR,
    *,
    data_stats: DataStats | None = None,
    history: HistoryContext | None = None,
    use_loop_body: bool = True,
    arch: str = "sm120",
    kernel_name: str | None = None,
) -> dict[str, float]:
    """Extract full C + T + D + W + H physical feature dictionary from final SASS or KernelIR."""
    akey = _norm_arch_key(arch)
    canon_arch = "sm_103a" if akey == "b300" else "sm_120"
    phy = SUBINSN_PHYSICS[akey]

    if isinstance(sass_text, KernelIR):
        kernel = sass_text
    else:
        kernels = parse_frozen_sass(sass_text, arch=canon_arch)
        if not kernels:
            kernel = KernelIR(
                name="unknown",
                arch=canon_arch,
                regcount=None,
                shared_bytes=0,
                directives=(),
                insns=(),
                blocks=(),
                loops=(),
                raw_text=sass_text,
            )
        elif kernel_name:
            kernel = next((k for k in kernels if k.name == kernel_name), kernels[0])
        else:
            kernel = kernels[0]

    all_insns = [_to_phys_view(ins) for ins in kernel.insns]
    body = _extract_loop_body(all_insns) if use_loop_body else all_insns
    n = max(1, len(body))

    d_stats = data_stats or DataStats()
    hist = history or HistoryContext()

    pipe_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    stall_sum = 0
    stall_s01 = 0
    stall_s02 = 0
    stall_s03_05 = 0
    stall_s06_11 = 0
    stall_s12_15 = 0
    yield_true = 0
    hmma_y1 = 0
    hmma_count = 0
    tcgen05_count = 0
    utchmma_count = 0
    utcqmma_count = 0
    utcomma_count = 0
    tcgen05_stall_sum = 0
    qmma_count = 0
    hmma_interlock_s02 = 0
    hmma_mid_stall = 0
    hmma_stall_sum = 0
    alu_count = 0
    alu_y0 = 0
    shfl_count = 0
    ffma_y0 = 0
    ffma_count = 0
    wait_count = 0
    bar_count = 0
    ldg_ef_count = 0
    ldg_ltc_count = 0
    ldg_total = 0

    urf_quad_excess_cy = 0.0
    urf_pair_excess_cy = 0.0
    udp_count = 0

    prev_src_by_port: dict[int, int] = {}
    port_repeats = [0, 0, 0]
    port_totals = [0, 0, 0]

    hmma_b_seq: list[int] = []
    hmma_a_seq: list[int] = []
    hmma_acc_seq: list[int] = []

    total_pj_dyn = 0.0
    shadow_theft_pj = 0.0
    tc_pj = 0.0
    mem_pj = 0.0
    udp_pj = 0.0
    vec_alu_pj = 0.0

    pending_var_bar: dict[str, int] = {}
    var_hide_stalls: list[int] = []
    running_cyc = 0

    prev_pipe: str | None = None
    same_pipe_serial = 0
    good_as_overlap = 0
    ab_overlap = 0

    # Detect valid Blackwell little-endian desc[URk] cache-policy pairs (0x12f00000 EF / 0x16f00000 ENL2)
    ef_desc_urs: set[int] = set()
    enl2_desc_urs: set[int] = set()
    ur_const: dict[int, int] = {}

    def _parse_u_const(tok: str) -> int | None:
        t = tok.strip()
        if t == "URZ":
            return 0
        m_u = re.fullmatch(r"UR(\d+)", t)
        if m_u:
            return ur_const.get(int(m_u.group(1)))
        try:
            return int(t, 0) & 0xFFFFFFFF
        except ValueError:
            return None

    for ins in all_insns:
        if not ins.dst_uregs:
            continue
        u = ins.dst_uregs[0]
        toks_u = [t.strip() for t in ins.operands_text.split(",") if t.strip()]
        val_u: int | None = None
        if ins.base_op == "UMOV" and len(toks_u) >= 2:
            val_u = _parse_u_const(toks_u[1])
        elif ins.base_op == "USHF" and len(toks_u) >= 4:
            v_src = _parse_u_const(toks_u[1])
            v_sh = _parse_u_const(toks_u[2])
            if v_src is not None and v_sh is not None:
                up_s = ins.opcode_full.upper()
                if ".R." in up_s:
                    val_u = (v_src >> (v_sh & 31)) & 0xFFFFFFFF
                elif ".L." in up_s:
                    val_u = (v_src << (v_sh & 31)) & 0xFFFFFFFF
        elif ins.base_op == "ULOP3" and len(toks_u) >= 5:
            va = _parse_u_const(toks_u[1])
            vb = _parse_u_const(toks_u[2])
            vc = _parse_u_const(toks_u[3])
            lut = _parse_u_const(toks_u[4])
            if va is not None and vb is not None and vc is not None and lut == 0xF8:
                val_u = (va | (vb & vc)) & 0xFFFFFFFF
        if val_u is not None:
            ur_const[u] = val_u
            if u % 2 == 1:
                if val_u == 0x12F00000:
                    ef_desc_urs.add(u - 1)
                elif val_u == 0x16F00000:
                    enl2_desc_urs.add(u - 1)
        else:
            ur_const.pop(u, None)

    stg_total = 0
    stg_ef_count = 0
    ldg_na_bare_count = 0
    mio_run = 0
    ldcu_run = 0
    sfu_run = 0
    mio_queue_excess_cy = 0.0
    y0_s01_count = 0
    mio_q_hw = int(phy["mio_q_hw"])
    ldcu_q_hw = int(phy["ldcu_q_hw"])
    sfu_q_hw = int(phy["sfu_q_hw"])

    sts128_run = 0
    sts128_throttle_run_cy = 0.0
    ldtm_16x256b_count = 0
    ldtm_16x256b_excess_cy = 0.0
    mufu_ex2_bf16x2_count = 0
    nonftz_ex2_wrapper_count = 0
    stl_count = 0
    ldl_count = 0
    b300_bra_lt4_count = 0
    s2r_uni_count = 0
    s2r_lane_count = 0
    s2ur_count = 0
    cs2r_count = 0
    cs2ur_count = 0
    usetmaxreg_try_alloc_count = 0
    bar_red_popc_count = 0
    tma_gather4_count = 0
    tma_scatter4_count = 0
    tma_w128_count = 0
    relinquish_alloc_permit_count = 0

    for b_idx, ins in enumerate(body):
        p = classify_pipe(ins.base_op)
        pipe_counts[p] += 1
        if prev_pipe is not None:
            pair_counts[(prev_pipe, p)] += 1
            if prev_pipe == p and p in ("CLASS_A", "CLASS_S", "PORT_B"):
                same_pipe_serial += 1
            elif {prev_pipe, p} == {"CLASS_A", "CLASS_S"}:
                good_as_overlap += 1
            elif {prev_pipe, p} == {"CLASS_A", "PORT_B"}:
                ab_overlap += 1
        prev_pipe = p

        st = max(1, ins.stall)
        up_full = ins.opcode_full.upper()
        stall_sum += st
        if st == 1:
            stall_s01 += 1
            if not ins.yield_flag and ins.base_op not in PIPE_CTRL:
                y0_s01_count += 1
        elif st == 2:
            stall_s02 += 1
        elif st <= 5:
            stall_s03_05 += 1
        elif st <= 11:
            stall_s06_11 += 1
        else:
            stall_s12_15 += 1

        is_sts128 = (ins.base_op == "STS" and ".128" in up_full) or (
            ins.base_op == "STSM" and (".4" in up_full or ".X4" in up_full)
        )
        if is_sts128:
            sts128_run += 1
        else:
            if akey == "b300" and sts128_run >= 3:
                sts128_throttle_run_cy += float(sts128_run) / 7.0
            sts128_run = 0

        if akey == "b300" and ins.base_op == "LDTM" and ("16DP256" in up_full or "16X256" in up_full):
            ldtm_16x256b_count += 1
            ldtm_16x256b_excess_cy += 1.25 * float(st)

        if ins.base_op == "FSETP" and ".GEU" in up_full and (
            "-126" in ins.operands_text or "0xc2fc0000" in ins.operands_text.lower()
        ):
            la_slice = body[b_idx + 1 : min(len(body), b_idx + 9)]
            has_ex2 = any(x.base_op == "MUFU" and ".EX2" in x.opcode_full.upper() for x in la_slice)
            has_pfmul = any(x.base_op == "FMUL" and x.pred_guard is not None for x in la_slice)
            if has_ex2 and has_pfmul:
                nonftz_ex2_wrapper_count += 1

        if ins.base_op in ("LDG", "STG", "LDS", "STS", "LDGSTS", "LDSM", "STSM"):
            mio_run += 1
            if mio_run > mio_q_hw:
                if ins.base_op == "STG":
                    drain = 10.0
                elif ins.base_op in ("STS", "STSM"):
                    drain = 4.0 if (".128" in up_full or ".4" in up_full or ".X4" in up_full) else 2.0
                elif ins.base_op in ("LDS", "LDSM"):
                    drain = 2.0
                else:
                    drain = 4.0
                mio_queue_excess_cy += max(0.0, drain - float(st))
            ldcu_run = 0
            sfu_run = 0
        elif ins.base_op == "LDCU":
            ldcu_run += 1
            if ldcu_run > ldcu_q_hw:
                mio_queue_excess_cy += max(0.0, 2.0 - float(st))
            mio_run = 0
            sfu_run = 0
        elif ins.base_op == "MUFU":
            is_bf16x2_ex2 = ".EX2" in up_full and ("BF16" in up_full or "F16" in up_full)
            if is_bf16x2_ex2:
                mufu_ex2_bf16x2_count += 1
            sfu_run += 1
            if sfu_run > sfu_q_hw:
                sfu_d = 4.0 if (akey == "b300" and ".EX2" in up_full and not is_bf16x2_ex2) else 8.0
                mio_queue_excess_cy += max(0.0, sfu_d - float(st))
            mio_run = 0
            ldcu_run = 0
        else:
            mio_run = max(0, mio_run - 1)
            ldcu_run = 0
            sfu_run = 0

        if ins.yield_flag:
            yield_true += 1
        if ins.wait_mask != "------":
            wait_count += 1
            for ch in ins.wait_mask:
                if ch != "-" and ch in pending_var_bar:
                    var_hide_stalls.append(running_cyc - pending_var_bar.pop(ch))
        if ins.wbar != "-":
            pending_var_bar[ins.wbar] = running_cyc
        if ins.base_op == "BAR":
            bar_count += 1

        if ins.base_op in PIPE_TC:
            hmma_count += 1
            if ins.base_op in TCGEN05_OPS:
                tcgen05_count += 1
                tcgen05_stall_sum += st
                if ins.base_op == "UTCHMMA":
                    utchmma_count += 1
                elif ins.base_op == "UTCQMMA":
                    utcqmma_count += 1
                elif ins.base_op == "UTCOMMA":
                    utcomma_count += 1
            if ins.base_op in ("QMMA", "OMMA", "UTCQMMA", "UTCOMMA"):
                qmma_count += 1
            hmma_stall_sum += st
            if ins.yield_flag:
                hmma_y1 += 1
                if st <= 2:
                    hmma_interlock_s02 += 1
            if 3 <= st <= 15:
                hmma_mid_stall += 1
            if len(ins.src_regs) >= 2:
                hmma_a_seq.append(ins.src_regs[0][0])
                hmma_b_seq.append(ins.src_regs[1][0])
            if ins.dst_regs:
                hmma_acc_seq.append(ins.dst_regs[0])
        elif ins.base_op == "SHFL":
            shfl_count += 1
        elif ins.base_op == "FFMA":
            ffma_count += 1
            if not ins.yield_flag:
                ffma_y0 += 1

        if p in ("CLASS_A", "CLASS_S", "PORT_B"):
            alu_count += 1
            if not ins.yield_flag:
                alu_y0 += 1

        has_enl2 = False
        if ins.base_op in ("LDG", "LDGSTS"):
            ldg_total += 1
            up = ins.opcode_full.upper()
            if ".EF" in up or any(f"desc[UR{u}]" in ins.operands_text for u in ef_desc_urs):
                ldg_ef_count += 1
            if "LTC" in up:
                ldg_ltc_count += 1
            has_enl2 = ".ENL2" in up or any(f"desc[UR{u}]" in ins.operands_text for u in enl2_desc_urs)
            if ins.base_op == "LDG" and ".NA" in up and not has_enl2:
                ldg_na_bare_count += 1
        elif ins.base_op == "STG":
            stg_total += 1
            up = ins.opcode_full.upper()
            if ".EF" in up or ".CS" in up or any(f"desc[UR{u}]" in ins.operands_text for u in ef_desc_urs):
                stg_ef_count += 1

        if ins.base_op == "STL":
            stl_count += 1
        elif ins.base_op == "LDL":
            ldl_count += 1
        elif ins.base_op == "BRA" and akey == "b300" and st < 4:
            b300_bra_lt4_count += 1
        elif ins.base_op == "S2R":
            if _PER_LANE_SR_RE.search(ins.operands_text):
                s2r_lane_count += 1
            else:
                s2r_uni_count += 1
        elif ins.base_op == "S2UR":
            s2ur_count += 1
        elif ins.base_op == "CS2R":
            cs2r_count += 1
        elif ins.base_op == "CS2UR":
            cs2ur_count += 1
        elif ins.base_op in ("USETMAXREG", "SETMAXREG") and (".TRY_ALLOC" in up_full or ".INC" in up_full):
            usetmaxreg_try_alloc_count += 1
        elif ins.base_op == "BAR" and ".POPC" in up_full:
            bar_red_popc_count += 1
        elif ins.base_op == "UTMALDG":
            if ".GATHER4" in up_full:
                tma_gather4_count += 1
            if ".W128" in up_full:
                tma_w128_count += 1
        elif ins.base_op == "UTMASTG" and ".SCATTER4" in up_full:
            tma_scatter4_count += 1
        elif ins.base_op == "UVIRTCOUNT":
            relinquish_alloc_permit_count += 1

        if p == "UDP":
            udp_count += 1
            q128, p64 = urf_quad_cost(ins)
            # RD10 Exact 128-bit Aligned-Quad URF Law:
            # SM120: T = max(1, #q); B300: T = 1 (UMOV) else max(2, #q)
            eff_u = urf_quad_issue_cycles(ins, arch=arch)
            urf_quad_excess_cy += max(0, eff_u - 1)
            urf_pair_excess_cy += max(0, p64 - 1)

        for port, (r, _) in enumerate(ins.src_regs[:3]):
            port_totals[port] += 1
            if prev_src_by_port.get(port) == r:
                port_repeats[port] += 1
            prev_src_by_port[port] = r

        pj = estimate_insn_pj_dyn(
            ins,
            arch=arch,
            delta_xor=d_stats.b_xor_toggle_density,
            has_enl2_desc=has_enl2,
        )
        total_pj_dyn += pj
        if p == "TC":
            tc_pj += pj
        elif p == "LSU":
            mem_pj += pj
            shadow_theft_pj += pj * SM120_SHADOW_THEFT_WEIGHT.get(ins.base_op, 0.9)
        elif p == "UDP":
            udp_pj += pj
            shadow_theft_pj += pj * SM120_SHADOW_THEFT_WEIGHT["UDP"]
        else:
            vec_alu_pj += pj
            shadow_theft_pj += pj * SM120_SHADOW_THEFT_WEIGHT.get(ins.base_op, 0.85)

        running_cyc += st

    if akey == "b300" and sts128_run >= 3:
        sts128_throttle_run_cy += float(sts128_run) / 7.0

    hmma_b_repeats = sum(1 for a, b in zip(hmma_b_seq, hmma_b_seq[1:]) if a == b)
    hmma_a_repeats = sum(1 for a, b in zip(hmma_a_seq, hmma_a_seq[1:]) if a == b)
    hmma_b_pairs = max(1, len(hmma_b_seq) - 1)
    hmma_b_repeat_rate = hmma_b_repeats / hmma_b_pairs if len(hmma_b_seq) > 1 else 0.0
    hmma_a_repeat_rate = hmma_a_repeats / hmma_b_pairs if len(hmma_a_seq) > 1 else 0.0

    tot_pairs = sum(pair_counts.values())
    pipe_entropy = 0.0
    if tot_pairs > 0:
        for cnt in pair_counts.values():
            pr = cnt / tot_pairs
            pipe_entropy -= pr * math.log2(pr)

    rf_feats = _estimate_rf_bank_model(body)

    # Delegate RFC & RD8/RD9 P0 soundness counts natively to sasskit.audit.rules_common!
    body_idxs = {v.idx for v in body}
    rfc_all = analyze_rfc_zero_write_snoop(kernel) if kernel.insns else []
    rfc_count = sum(1 for h in rfc_all if h.get("insn_idx") in body_idxs) if use_loop_body else len(rfc_all)
    rd8_counts = count_rd8_p0_soundness_violations(kernel, canon_arch) if kernel.insns else {}
    rd8_err_count = sum(rd8_counts.values())
    usetmaxreg_ungated_spin_count = int(rd8_counts.get("COM-025:usetmaxreg_ungated_spin_leak", 0))
    usetmaxreg_spin_leak_w = (
        float(USETMAXREG_PHYSICS[akey]["ungated_spin_leak_1cta_w" if akey == "b300" else "ungated_spin_leak_sleep_w"])
        if usetmaxreg_ungated_spin_count > 0
        else 0.0
    )

    reuse_pj_saved = rf_feats["t_reuse_hits"] * float(phy["reuse_hit_save"])
    bank_conflict_pj = rf_feats["c_rf_extra_bank_cy"] * float(phy["bank_conflict_cy_pj"])
    y0_rfc_flush_pj = rf_feats.get("t_rfc_live_flushes_y0", 0.0) * float(phy.get("yield_rfc_flush_pj", 98.5))
    tc_exp_delta = tc_pj * float(phy["setd_tc_intra_exp_frac"]) * ((d_stats.exp_toggle_rate - 0.35) / 0.35)
    total_pj_dyn = max(1.0, total_pj_dyn - reuse_pj_saved + bank_conflict_pj + y0_rfc_flush_pj + tc_exp_delta)

    n_bars_all = sum(1 for x in all_insns if x.base_op == "BAR")
    n_loops = len(_extract_all_loop_bodies(all_insns)) if use_loop_body else 1
    bar_before_drain = 1.0 if (n_bars_all >= 3 and n_loops >= 2) else 0.0
    shfl_ffma_warp_spec = 1.0 if (shfl_count >= 4 and ffma_count >= 4 and n_loops >= 2) else 0.0

    warp_tc_count = max(0, hmma_count - tcgen05_count)
    eff_stall_sum = max(float(stall_sum), 16.0 * warp_tc_count) if warp_tc_count >= 4 else float(stall_sum)
    # RD10 STL L2 write-through wall: chip-wide 4.11 TB/s (SM120) / 8.71 TB/s (B300)
    stl_wall_extra_cy = float(stl_count) * (6.0 if akey == "sm120" else 3.0)
    est_cycles = (
        eff_stall_sum
        + rf_feats["c_rf_extra_bank_cy"]
        + urf_quad_excess_cy
        + 0.5 * same_pipe_serial
        + sts128_throttle_run_cy
        + ldtm_16x256b_excess_cy
        + stl_wall_extra_cy
    )
    naive_cycles = float(stall_sum) + urf_quad_excess_cy

    raw_rc = kernel.regcount
    if raw_rc is not None and int(raw_rc) > 0:
        eff_regcount = int(raw_rc)
    else:
        max_r = 0
        for ins in all_insns:
            for r in ins.dst_regs:
                if r < 255:
                    max_r = max(max_r, r)
            for r, _ in ins.src_regs:
                if r < 255:
                    max_r = max(max_r, r)
        eff_regcount = max(8, ((max_r + 1 + SM120_SHADOW_REGS + 7) // 8) * 8)

    eff_ctas_sm, eff_warps_sm, eff_occ_frac = compute_blackwell_occupancy(
        eff_regcount,
        max(1, int(round(hist.active_warps_per_cta))),
        int(kernel.shared_bytes or 0),
        arch=arch,
    )
    y0_s01_floor_excess_cy = float(y0_s01_count) if (eff_warps_sm / 4.0) <= 1.0 else 0.0

    pj_per_cycle = total_pj_dyn / max(est_cycles, 1.0)
    has_tc = 1.0 if hmma_count > 0 else 0.0
    shadow_theft_per_cycle = (shadow_theft_pj / max(est_cycles, 1.0)) * has_tc
    mean_var_hide = float(sum(var_hide_stalls) / len(var_hide_stalls)) if var_hide_stalls else 0.0

    return {
        # ---- Set C ----
        "c_n_insns_total": float(len(all_insns)),
        "c_n_insns_loop": float(len(body)),
        "c_stall_sum": float(stall_sum),
        "c_mean_stall": stall_sum / n,
        "c_est_cycles": est_cycles,
        "c_naive_cycles": naive_cycles,
        "c_log_est_cycles": math.log(max(est_cycles, 1.0)),
        "c_hmma_count": float(hmma_count),
        "c_hmma_stall_sum": float(hmma_stall_sum),
        "c_tcgen05_count": float(tcgen05_count),
        "c_utchmma_count": float(utchmma_count),
        "c_utcqmma_count": float(utcqmma_count),
        "c_utcomma_count": float(utcomma_count),
        "c_tcgen05_stall_sum": float(tcgen05_stall_sum),
        "c_sts128_throttle_run_cy": float(sts128_throttle_run_cy),
        "c_ldtm_16x256b_count": float(ldtm_16x256b_count),
        "c_ldtm_16x256b_excess_cy": float(ldtm_16x256b_excess_cy),
        "c_mufu_ex2_bf16x2_count": float(mufu_ex2_bf16x2_count),
        "c_mufu_ex2_bf16x2_frac": mufu_ex2_bf16x2_count / n,
        "c_nonftz_ex2_wrapper_count": float(nonftz_ex2_wrapper_count),
        "c_stl_count": float(stl_count),
        "c_ldl_count": float(ldl_count),
        "c_b300_bra_lt4_count": float(b300_bra_lt4_count),
        "c_s2r_uni_count": float(s2r_uni_count),
        "c_s2r_lane_count": float(s2r_lane_count),
        "c_s2ur_count": float(s2ur_count),
        "c_cs2r_count": float(cs2r_count),
        "c_cs2ur_count": float(cs2ur_count),
        "c_usetmaxreg_try_alloc_count": float(usetmaxreg_try_alloc_count),
        "c_usetmaxreg_ungated_spin_count": float(usetmaxreg_ungated_spin_count),
        "c_bar_red_popc_count": float(bar_red_popc_count),
        "c_tma_gather4_count": float(tma_gather4_count),
        "c_tma_scatter4_count": float(tma_scatter4_count),
        "c_tma_w128_count": float(tma_w128_count),
        "c_relinquish_alloc_permit_count": float(relinquish_alloc_permit_count),
        "c_pipe_class_a_frac": pipe_counts["CLASS_A"] / n,
        "c_pipe_class_s_frac": pipe_counts["CLASS_S"] / n,
        "c_pipe_port_b_frac": pipe_counts["PORT_B"] / n,
        "c_pipe_tc_frac": pipe_counts["TC"] / n,
        "c_pipe_lsu_frac": pipe_counts["LSU"] / n,
        "c_pipe_udp_frac": pipe_counts["UDP"] / n,
        "c_pipe_xu_frac": pipe_counts["XU"] / n,
        "c_same_pipe_serial_rate": same_pipe_serial / n,
        "c_good_as_overlap_rate": good_as_overlap / n,
        "c_ab_overlap_rate": ab_overlap / n,
        "c_urf_quad_excess_cy": urf_quad_excess_cy,
        "c_urf_pair_excess_cy": urf_pair_excess_cy,
        "c_urf_quad_minus_pair": urf_quad_excess_cy - urf_pair_excess_cy,
        "c_mean_var_hide_cy": mean_var_hide,
        "c_wait_frac": wait_count / n,
        "c_regcount": float(eff_regcount),
        "c_shared_kb": float(kernel.shared_bytes) / 1024.0,
        "c_mio_queue_excess_cy": float(mio_queue_excess_cy),
        "c_y0_s01_floor_excess_cy": float(y0_s01_floor_excess_cy),
        **rf_feats,
        # ---- Set T ----
        "t_src0_repeat_rate": port_repeats[0] / max(1, port_totals[0]),
        "t_src1_repeat_rate": port_repeats[1] / max(1, port_totals[1]),
        "t_src2_repeat_rate": port_repeats[2] / max(1, port_totals[2]),
        "t_hmma_b_repeat_rate": hmma_b_repeat_rate,
        "t_hmma_a_repeat_rate": hmma_a_repeat_rate,
        "t_hmma_b_repeats": float(hmma_b_repeats),
        "t_pipe_entropy": pipe_entropy,
        "t_stall_s01_frac": stall_s01 / n,
        "t_stall_s02_frac": stall_s02 / n,
        "t_stall_s03_05_frac": stall_s03_05 / n,
        "t_stall_s06_11_frac": stall_s06_11 / n,
        "t_stall_s12_15_frac": stall_s12_15 / n,
        "t_total_pj_dyn_k": total_pj_dyn / 1000.0,
        "t_log_total_pj_dyn": math.log(max(total_pj_dyn, 1.0)),
        "t_pj_per_cycle": pj_per_cycle,
        "t_tc_pj_share": tc_pj / max(total_pj_dyn, 1.0),
        "t_mem_pj_share": mem_pj / max(total_pj_dyn, 1.0),
        "t_udp_pj_share": udp_pj / max(total_pj_dyn, 1.0),
        "t_vec_alu_pj_share": vec_alu_pj / max(total_pj_dyn, 1.0),
        "t_udp_to_vec_ratio": udp_count / max(1, pipe_counts["CLASS_A"] + pipe_counts["PORT_B"] + pipe_counts["CLASS_S"]),
        "t_ldg_ef_frac": ldg_ef_count / max(1, ldg_total),
        "t_ldg_ltc_frac": ldg_ltc_count / max(1, ldg_total),
        "t_stg_ef_spill_frac": stg_ef_count / max(1, stg_total),
        "t_ldg_na_bare_frac": ldg_na_bare_count / max(1, ldg_total),
        "t_reuse_pj_saved_k": reuse_pj_saved / 1000.0,
        "t_bank_conflict_pj_k": bank_conflict_pj / 1000.0,
        "t_rfc_hazard_count": float(rfc_count),
        "t_rd8_hazard_count": float(rd8_err_count),
        "t_usetmaxreg_spin_leak_w": float(usetmaxreg_spin_leak_w),
        # ---- Set D ----
        "d_b_xor_toggle_density": d_stats.b_xor_toggle_density,
        "d_b_hamming_mean": d_stats.b_hamming_mean,
        "d_b_zero_frac": d_stats.b_zero_frac,
        "d_a_zero_frac": d_stats.a_zero_frac,
        "d_exp_toggle_rate": d_stats.exp_toggle_rate,
        "d_addr_repeat_rate": d_stats.addr_repeat_rate,
        "d_inter_hmma_b_toggle": (1.0 - hmma_b_repeat_rate) * d_stats.b_xor_toggle_density,
        "d_inter_rf_toggle": (1.0 - (port_repeats[0] / max(1, port_totals[0]))) * d_stats.b_hamming_mean,
        # ---- Set W ----
        "w_yield_true_frac": yield_true / n,
        "w_hmma_y1_frac": hmma_y1 / max(1, hmma_count),
        "w_qmma_frac": qmma_count / max(1, hmma_count),
        "w_hmma_interlock_s02_frac": hmma_interlock_s02 / max(1, hmma_count),
        "w_hmma_mid_stall_frac": hmma_mid_stall / max(1, hmma_count),
        "w_alu_y0_frac": alu_y0 / max(1, alu_count),
        "w_ffma_y0_frac": ffma_y0 / max(1, ffma_count),
        "w_shfl_ffma_coexist": shfl_ffma_warp_spec,
        "w_bar_before_drain": bar_before_drain,
        "w_bar_density": bar_count / n,
        "w_has_tc": has_tc,
        "w_shadow_theft_pj_k": shadow_theft_pj / 1000.0,
        "w_shadow_theft_per_cy": shadow_theft_per_cycle,
        "w_active_warps": hist.active_warps_per_cta,
        "w_ctas_per_sm": hist.ctas_per_sm,
        "w_eff_ctas_per_sm": float(eff_ctas_sm),
        "w_eff_warps_per_sm": float(eff_warps_sm),
        "w_occ_frac": float(eff_occ_frac),
        "w_log_occ_warps": math.log(max(1.0, float(eff_warps_sm))),
        # ---- Set H ----
        "h_prefix_power_w": hist.prefix_power_w,
        "h_prefix_duration_ms": hist.prefix_duration_ms,
        "h_gov_fast": hist.governor_state_fast,
        "h_gov_slow": hist.governor_state_slow,
        "h_temp_start_c": hist.temp_start_c,
        "h_power_cap_w": hist.power_cap_w,
        "h_suffix_tdp_capped": hist.suffix_is_tdp_capped,
        "h_suffix_compute_intensity": hist.suffix_compute_intensity,
        "h_regime_steady": hist.regime_steady_state,
        # Key physics interactions
        "x_pj_x_steady": (total_pj_dyn / 1000.0) * hist.regime_steady_state,
        "x_shadow_x_gov": shadow_theft_per_cycle * (0.5 + 0.5 * hist.governor_state_fast),
        "x_cyc_x_uncapped": math.log(max(est_cycles, 1.0)) * (1.0 - hist.governor_state_fast),
    }


def feature_diff(cand_feats: dict[str, float], base_feats: dict[str, float]) -> dict[str, float]:
    """Compute pairwise differences ``phi(v) - phi(b)`` plus key baseline regime indicators."""
    diff: dict[str, float] = {}
    for k, v in cand_feats.items():
        if k.startswith("h_") or k.startswith("d_"):
            diff[k] = v
        else:
            diff[f"d_{k}"] = v - base_feats.get(k, 0.0)
    for bk in (
        "c_log_est_cycles",
        "t_log_total_pj_dyn",
        "t_pj_per_cycle",
        "w_shadow_theft_per_cy",
        "w_has_tc",
        "w_qmma_frac",
        "c_pipe_lsu_frac",
        "c_pipe_udp_frac",
    ):
        diff[f"base_{bk}"] = base_feats.get(bk, 0.0)

    d_log_cyc = cand_feats["c_log_est_cycles"] - base_feats["c_log_est_cycles"]
    d_log_pj = cand_feats["t_log_total_pj_dyn"] - base_feats["t_log_total_pj_dyn"]
    tdp_pressure = min(1.0, max(0.0, (base_feats["t_pj_per_cycle"] - 250.0) / 800.0))
    diff["inter_d_log_pj_x_tdp"] = d_log_pj * tdp_pressure * cand_feats["h_regime_steady"]
    diff["inter_d_log_cyc_x_tdp"] = d_log_cyc * tdp_pressure * cand_feats["h_regime_steady"]
    diff["inter_d_log_pj_x_gov"] = d_log_pj * cand_feats["h_gov_fast"]
    diff["inter_d_shadow_x_tdp"] = (
        cand_feats["w_shadow_theft_per_cy"] - base_feats["w_shadow_theft_per_cy"]
    ) * tdp_pressure

    has_tc_pair = max(base_feats.get("w_has_tc", 0.0), cand_feats.get("w_has_tc", 0.0))

    def _tc_yield_alu(ft: dict[str, float]) -> float:
        is_tc5_only = ft.get("c_tcgen05_count", 0.0) > 0.5 and (
            ft.get("c_hmma_count", 0.0) - ft.get("c_tcgen05_count", 0.0)
        ) < 0.5
        if is_tc5_only:
            return ft.get("w_alu_y0_frac", 0.0)
        return ft.get("w_hmma_interlock_s02_frac", 0.0) * (0.20 + 0.80 * ft.get("w_alu_y0_frac", 0.0))

    c_tc_s02_alu = _tc_yield_alu(cand_feats)
    b_tc_s02_alu = _tc_yield_alu(base_feats)
    diff["inter_d_tc_s02_alu"] = (c_tc_s02_alu - b_tc_s02_alu) * has_tc_pair
    qmma_f = max(base_feats.get("w_qmma_frac", 0.0), cand_feats.get("w_qmma_frac", 0.0))
    diff["inter_d_qmma_s02_x_steady"] = (c_tc_s02_alu - b_tc_s02_alu) * qmma_f * cand_feats["h_regime_steady"]

    c_ef = cand_feats.get("t_ldg_ef_frac", 0.0)
    b_ef = base_feats.get("t_ldg_ef_frac", 0.0)
    c_ef_full = c_ef if c_ef > 0.75 else 0.0
    b_ef_full = b_ef if b_ef > 0.75 else 0.0
    diff["inter_d_l2_ef_x_tc_full"] = (c_ef_full - b_ef_full) * has_tc_pair
    return diff
